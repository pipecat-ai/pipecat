#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import tempfile
import textwrap
import unittest
import warnings
from pathlib import Path

from loguru import logger

from pipecat.evals.scenario import (
    EvalClientFunction,
    EvalExpectation,
    EvalFunctionCall,
    EvalRubric,
    EvalScenarioFile,
    EvalScriptScenario,
    EvalScriptTurn,
    EvalSendAfter,
    EvalSimulationScenario,
    load_scenario_file,
)


def _write(yaml_text: str) -> Path:
    """Write yaml_text to a temp file and return the path."""
    f = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8")
    f.write(yaml_text)
    f.close()
    return Path(f.name)


def _script(path: Path) -> EvalScriptScenario:
    """Load a file holding one scripted scenario's own keys at its top level.

    The keys become the one entry of a ``scenarios:`` list in a file named ``t``,
    written beside the original so relative paths resolve the same.
    """
    lines = textwrap.dedent(path.read_text(encoding="utf-8")).strip("\n").splitlines()
    entry = "\n".join([f"  - {lines[0]}", *(f"    {line}" for line in lines[1:])])
    group = path.with_name(f"{path.stem}.group.yaml")
    group.write_text(f"name: t\nscenarios:\n{entry}\n", encoding="utf-8")
    scenario = EvalScenarioFile.load(group).scenarios[0]
    assert isinstance(scenario, EvalScriptScenario)
    return scenario


GROUP = """
name: turn_completion
judge: {modality: text}
context:
  - role: system
    content: "You are a travel assistant."
stop_on_failure: false

scenarios:
  - name: short_answer
    turns:
      - user: "Japan."
        expect: [{event: response}]
  - name: with_history
    stop_on_failure: true
    context:
      - role: system
        content: "You are a travel assistant."
      - role: assistant
        content: "Where would you go?"
    turns:
      - user: "Japan."
        expect: [{event: response}]
"""


class TestScenarioGroups(unittest.TestCase):
    def test_a_file_of_one_scenario_names_it_under_the_file(self):
        scenarios = EvalScenarioFile.load(
            _write("name: greet\nscenarios:\n  - name: greet\n    turns: [{user: hi}]\n")
        )
        self.assertEqual([s.name for s in scenarios], ["greet/greet"])

    def test_a_flat_file_is_deprecated_and_keeps_its_name(self):
        with self.assertWarns(DeprecationWarning) as cm:
            scenarios = EvalScenarioFile.load(_write("name: greet\nturns: [{user: hi}]\n"))
        self.assertEqual([s.name for s in scenarios], ["greet"])
        self.assertIn("`scenarios:` list", str(cm.warning))

    def test_entries_are_named_under_the_group(self):
        scenarios = EvalScenarioFile.load(_write(GROUP))
        self.assertEqual(
            [s.name for s in scenarios],
            ["turn_completion/short_answer", "turn_completion/with_history"],
        )
        self.assertTrue(all(isinstance(s, EvalScriptScenario) for s in scenarios))

    def test_header_keys_are_defaults_and_an_entry_replaces_a_whole_value(self):
        short, history = EvalScenarioFile.load(_write(GROUP))
        # Inherited from the header.
        self.assertEqual(
            short.context, [{"role": "system", "content": "You are a travel assistant."}]
        )
        self.assertFalse(short.stop_on_failure)
        self.assertFalse(short.bot_audio)
        # Replaced as a whole, not merged.
        self.assertEqual(len(history.context), 2)
        self.assertEqual(history.context[1]["role"], "assistant")
        self.assertTrue(history.stop_on_failure)
        self.assertFalse(history.bot_audio)

    def test_entries_can_be_simulations(self):
        scenarios = EvalScenarioFile.load(
            _write(
                """
                name: diner
                persona: "An impatient diner."
                success: "the bot confirms"
                scenarios:
                  - name: book
                    goal: "Book a table."
                  - name: cancel
                    goal: "Cancel a booking."
                """
            )
        )
        self.assertTrue(all(isinstance(s, EvalSimulationScenario) for s in scenarios))
        self.assertEqual([s.goal for s in scenarios], ["Book a table.", "Cancel a booking."])
        self.assertEqual(scenarios["diner/book"].persona, "An impatient diner.")

    def test_an_entry_with_success_and_no_persona_or_turns_is_a_rubric(self):
        scenarios = EvalScenarioFile.load(
            _write(
                """
                name: diner
                judge: {eval: {service: ollama, model: judge}}
                metrics:
                  - name: politeness
                    criterion: "stays polite"
                scenarios:
                  - name: simulated
                    persona: "An impatient diner."
                    goal: "Book a table."
                    success: "the bot booked a table"
                  - name: production
                    success: "the bot booked the table the caller asked for"
                """
            )
        )
        self.assertIsInstance(scenarios["diner/simulated"], EvalSimulationScenario)
        rubric = scenarios["diner/production"]
        assert isinstance(rubric, EvalRubric)
        self.assertEqual(rubric.success, "the bot booked the table the caller asked for")
        # The file's defaults are merged in, as for any entry.
        self.assertEqual([m.name for m in rubric.metrics], ["politeness"])
        self.assertEqual(rubric.judge, {"service": "ollama", "model": "judge"})

    def test_a_rubric_leaves_out_the_measured_metrics_it_takes_from_the_file(self):
        scenarios = EvalScenarioFile.load(
            _write(
                """
                name: diner
                metrics:
                  - name: politeness
                    criterion: "stays polite"
                  - measure: words
                    max_value: 40
                scenarios:
                  - name: simulated
                    persona: "An impatient diner."
                    goal: "Book a table."
                    success: "the bot booked a table"
                  - name: production
                    success: "the bot booked the table the caller asked for"
                """
            )
        )
        simulated = scenarios["diner/simulated"]
        assert isinstance(simulated, EvalSimulationScenario)
        self.assertEqual([m.name for m in simulated.metrics], ["politeness", "words"])
        production = scenarios["diner/production"]
        self.assertEqual([m.name for m in production.metrics], ["politeness"])

    def test_a_rubric_refuses_a_measured_metric_it_lists_itself(self):
        path = _write(
            """
            name: diner
            scenarios:
              - name: production
                success: "the bot booked a table"
                metrics:
                  - measure: words
                    max_value: 40
            """
        )
        with self.assertRaisesRegex(ValueError, "metric 'words' is measured"):
            EvalScenarioFile.load(path)

    def test_a_file_knows_its_name_and_path_and_finds_a_scenario_by_name(self):
        path = _write(GROUP)
        file = EvalScenarioFile.load(path)
        self.assertEqual((file.name, file.path, len(file)), ("turn_completion", path, 2))
        self.assertEqual(file["turn_completion/with_history"].name, "turn_completion/with_history")
        with self.assertRaises(KeyError) as cm:
            file["turn_completion/nope"]
        self.assertIn("no scenario called 'turn_completion/nope'", str(cm.exception))

    def test_the_class_loaders_are_deprecated(self):
        with self.assertWarns(DeprecationWarning):
            scenario = EvalScriptScenario.load(_write("name: greet\nturns: [{user: hi}]\n"))
        self.assertEqual(scenario.name, "greet")
        with self.assertWarns(DeprecationWarning):
            simulation = EvalSimulationScenario.load(
                _write("name: s\npersona: p\ngoal: g\nsuccess: s\n")
            )
        self.assertEqual(simulation.goal, "g")

    def test_load_scenario_file_is_deprecated_and_wants_a_lone_scenario(self):
        with self.assertWarns(DeprecationWarning):
            scenario = load_scenario_file(
                _write("name: greet\nscenarios:\n  - name: greet\n    turns: [{user: hi}]\n")
            )
        self.assertEqual(scenario.name, "greet/greet")
        with self.assertWarns(DeprecationWarning), self.assertRaises(ValueError) as cm:
            load_scenario_file(_write(GROUP))
        self.assertIn("holds 2 scenarios", str(cm.exception))

    def test_group_needs_a_name(self):
        with self.assertRaises(ValueError) as cm:
            EvalScenarioFile.load(_write("scenarios: [{name: a, turns: []}]\n"))
        self.assertIn("missing or invalid 'name:'", str(cm.exception))

    def test_a_file_that_is_not_valid_yaml_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "not valid YAML"):
            EvalScenarioFile.load(_write("name: broken\nscenarios: [\n"))

    def test_group_needs_entries(self):
        with self.assertRaises(ValueError) as cm:
            EvalScenarioFile.load(_write("name: g\nscenarios: []\n"))
        self.assertIn("non-empty list", str(cm.exception))

    def test_entry_needs_a_name(self):
        with self.assertRaises(ValueError) as cm:
            EvalScenarioFile.load(_write("name: g\nscenarios: [{turns: []}]\n"))
        self.assertIn("scenario #0 needs a 'name:'", str(cm.exception))

    def test_entry_cannot_nest_a_group(self):
        with self.assertRaises(ValueError) as cm:
            EvalScenarioFile.load(_write("name: g\nscenarios: [{name: a, scenarios: []}]\n"))
        self.assertIn("cannot hold a 'scenarios:'", str(cm.exception))

    def test_duplicate_entry_names_rejected(self):
        with self.assertRaises(ValueError) as cm:
            EvalScenarioFile.load(
                _write("name: g\nscenarios: [{name: a, turns: []}, {name: a, turns: []}]\n")
            )
        self.assertIn("duplicate scenario names: g/a", str(cm.exception))

    def test_unknown_file_key_rejected(self):
        with self.assertRaises(ValueError) as cm:
            EvalScenarioFile.load(
                _write("name: g\nstop_on_failures: false\nscenarios: [{name: a, turns: []}]\n")
            )
        message = str(cm.exception)
        self.assertIn("unknown key 'stop_on_failures'", message)
        self.assertIn("stop_on_failure", message)

    def test_unknown_entry_key_rejected(self):
        with self.assertRaises(ValueError) as cm:
            EvalScenarioFile.load(_write("name: g\nscenarios: [{name: a, turn: []}]\n"))
        self.assertIn("scenario #0: unknown key 'turn'", str(cm.exception))

    def test_checks_anchor_holder_is_a_file_key(self):
        # rcs scenario files keep top-level `checks:` as YAML anchor holders.
        scenarios = EvalScenarioFile.load(
            _write("name: g\nchecks: {a: 1}\nscenarios: [{name: a, turns: []}]\n")
        )
        self.assertEqual([s.name for s in scenarios], ["g/a"])

    def test_every_file_in_the_repo_still_loads(self):
        # The allowlists have to cover the shape the repo's own scenarios use.
        from pathlib import Path

        root = Path(__file__).resolve().parents[1] / "evals"
        files = sorted(root.rglob("*.yaml"))
        self.assertTrue(files)
        for path in files:
            with self.subTest(path=str(path)):
                try:
                    data = _load_mapping(path)
                except ValueError:
                    continue  # a fragment, not a scenario file
                if not isinstance(data, dict) or "name" not in data:
                    continue
                EvalScenarioFile.load(path)

    def test_entry_errors_name_the_file(self):
        path = _write("name: g\nscenarios: [{name: a, turns: [{user: hi, expect: nope}]}]\n")
        with self.assertRaises(ValueError) as cm:
            EvalScenarioFile.load(path)
        self.assertIn(str(path), str(cm.exception))


class TestScenarioFacade(unittest.TestCase):
    def test_both_kinds_and_the_released_names_import_from_scenario(self):
        import pipecat.evals.scenario as scenario

        for name in (
            "EvalScriptScenario",
            "EvalScriptTurn",
            "EvalExpectation",
            "EvalFunctionCall",
            "EvalSendAfter",
            "EvalSimulationScenario",
            "EvalSimulationMetric",
            "describe_config",
            "describe_simulation",
            "load_scenario_file",
            "EvalScenario",
            "EvalTurn",
        ):
            self.assertTrue(hasattr(scenario, name), name)


class TestEvalsScenarioParser(unittest.TestCase):
    def test_minimal_valid(self):
        s = _script(
            _write(
                """
                name: minimal
                turns:
                  - user: "hello"
                    expect:
                      - event: user_started_speaking
                """
            )
        )
        self.assertEqual(s.name, "t/minimal")
        self.assertEqual(len(s.turns), 1)
        self.assertEqual(s.turns[0].user, "hello")
        self.assertEqual(s.turns[0].expect[0].event, "user_started_speaking")
        self.assertIsNone(s.turns[0].send_after)
        # bot_audio defaults to False: evals are text/silent unless they opt in.
        self.assertFalse(s.bot_audio)
        self.assertIsNone(s.transcriber)

    def test_judge_audio_modality_enables_transcriber(self):
        s = _script(
            _write(
                "name: a\n"
                "judge:\n"
                "  modality: audio\n"
                "  transcription: {service: whisper, model: base}\n"
                "turns: [{user: hi, expect: [{event: tts_response, eval: ok}]}]\n"
            )
        )
        self.assertTrue(s.bot_audio)
        self.assertEqual(s.transcriber, {"service": "whisper", "model": "base"})

    def test_judge_audio_requires_transcription(self):
        with self.assertRaises(ValueError) as cm:
            _script(
                _write(
                    "name: a\njudge: {modality: audio}\n"
                    "turns: [{user: hi, expect: [{event: tts_response, eval: ok}]}]\n"
                )
            )
        self.assertIn("transcription", str(cm.exception))

    def test_judge_invalid_modality_rejected(self):
        with self.assertRaises(ValueError):
            _script(
                _write(
                    "name: a\njudge: {modality: bogus}\n"
                    "turns: [{user: hi, expect: [{event: llm_started}]}]\n"
                )
            )

    def test_user_audio_modality(self):
        s = _script(
            _write(
                "name: a\n"
                "user:\n"
                "  modality: audio\n"
                "  speech: {service: cartesia, voice: v1}\n"
                "turns: [{user: hi, expect: [{event: llm_started}]}]\n"
            )
        )
        self.assertTrue(s.user_audio)
        self.assertEqual(s.user_speech, {"service": "cartesia", "voice": "v1"})

    def test_user_turn_with_pauses(self):
        s = _script(
            _write(
                "name: a\n"
                "user: {modality: audio, speech: {service: kokoro, voice: v1}}\n"
                "turns:\n"
                "  - user: ['So last week I went to', {pause_ms: 2000}, 'Spain.']\n"
            )
        )
        turn = s.turns[0]
        self.assertEqual(turn.user, "So last week I went to Spain.")
        self.assertEqual(turn.parts, ["So last week I went to", 2000, "Spain."])

    def test_a_turn_can_pause_up_to_the_limit(self):
        s = _script(
            _write(
                "name: a\n"
                "user: {modality: audio, speech: {service: kokoro, voice: v1}}\n"
                "turns: [{user: ['Hi', {pause_ms: 30000}, 'so', {pause_ms: 30000}]}]\n"
            )
        )
        self.assertEqual(s.turns[0].parts, ["Hi", 30000, "so", 30000])

    def test_user_turn_pauses_are_validated(self):
        audio = "user: {modality: audio, speech: {service: kokoro, voice: v1}}\n"
        cases = {
            "pauses but no text": audio + "turns: [{user: [{pause_ms: 500}]}]\n",
            "items must be text": audio + "turns: [{user: ['Hi', {pause_ms: 0}]}]\n",
            "text modality": "turns: [{user: ['Hi', {pause_ms: 500}, 'there']}]\n",
            "60001 ms in total": audio + "turns: [{user: ['Hi', {pause_ms: 60001}]}]\n",
            "60500 ms in total": (
                audio + "turns: [{user: ['Hi', {pause_ms: 30000}, 'so', {pause_ms: 30500}]}]\n"
            ),
        }
        for message, body in cases.items():
            with self.subTest(message=message):
                with self.assertRaises(ValueError) as cm:
                    _script(_write("name: a\n" + body))
                self.assertIn(message, str(cm.exception))

    def test_user_audio_requires_speech(self):
        with self.assertRaises(ValueError) as cm:
            _script(
                _write(
                    "name: a\nuser: {modality: audio}\n"
                    "turns: [{user: hi, expect: [{event: llm_started}]}]\n"
                )
            )
        self.assertIn("speech", str(cm.exception))

    def test_response_event_resolves_to_modality(self):
        # judge.modality audio -> response stays response (the audio transcription)
        audio = _script(
            _write(
                "name: a\n"
                "judge: {modality: audio, transcription: {service: whisper}}\n"
                "turns: [{user: hi, expect: [{event: response, eval: ok}]}]\n"
            )
        )
        self.assertEqual(audio.turns[0].expect[0].event, "response")
        # text (default) -> response falls back to llm_response (no audio)
        text = _script(
            _write("name: a\nturns: [{user: hi, expect: [{event: response, eval: ok}]}]\n")
        )
        self.assertEqual(text.turns[0].expect[0].event, "llm_response")

    def test_tts_response_in_text_modality_rejected(self):
        with self.assertRaises(ValueError) as cm:
            _script(
                _write("name: a\nturns: [{user: hi, expect: [{event: tts_response, eval: ok}]}]\n")
            )
        self.assertIn("tts_response", str(cm.exception))

    def test_all_expectation_fields(self):
        s = _script(
            _write(
                """
                name: all_fields
                turns:
                  - user: "x"
                    expect:
                      - event: llm_response
                        within_ms: 500
                        text_contains: "bar"
                        text_excludes: "baz"
                        eval: "is friendly"
                """
            )
        )
        exp = s.turns[0].expect[0]
        self.assertEqual(exp.within_ms, 500)
        self.assertEqual(exp.text_contains, "bar")
        self.assertEqual(exp.text_excludes, "baz")
        self.assertEqual(exp.eval, "is friendly")
        self.assertIsNone(exp.calls)
        self.assertFalse(exp.absent)

    def test_text_matches_parsed(self):
        s = _script(
            _write(
                """
                name: matches
                turns:
                  - user: "x"
                    expect:
                      - event: llm_response
                        text_matches: "^Hi"
                      - event: llm_response
                        text_matches: ["^Hi", "!$"]
                """
            )
        )
        self.assertEqual(s.turns[0].expect[0].text_matches, ["^Hi"])
        self.assertEqual(s.turns[0].expect[1].text_matches, ["^Hi", "!$"])

    def test_text_matches_rejects_bad_patterns(self):
        for value in ('"(unclosed"', "[1, 2]"):
            with self.assertRaises(ValueError):
                _script(
                    _write(
                        f"""
                        name: bad_matches
                        turns:
                          - user: "x"
                            expect:
                              - event: llm_response
                                text_matches: {value}
                        """
                    )
                )

    def test_allow_continue_false_parsed(self):
        s = _script(
            _write(
                """
                name: final
                turns:
                  - user: "x"
                    expect:
                      - event: llm_response
                        eval: "says it is still working"
                        allow_continue: false
                      - event: llm_response
                        eval: "gives the result"
                """
            )
        )
        self.assertIs(s.turns[0].expect[0].allow_continue, False)
        self.assertIsNone(s.turns[0].expect[1].allow_continue)

    def test_allow_continue_needs_eval_and_a_boolean(self):
        for extra in (
            "allow_continue: false",
            'eval: "x"\n                                allow_continue: no way',
        ):
            with self.assertRaises(ValueError):
                _script(
                    _write(
                        f"""
                        name: bad_allow_continue
                        turns:
                          - user: "x"
                            expect:
                              - event: llm_response
                                {extra}
                        """
                    )
                )

    def test_absent_expectation_parsed(self):
        s = _script(
            _write(
                """
                name: absent
                turns:
                  - user: "x"
                    expect:
                      - event: llm_response
                        eval: "answers"
                      - event: llm_response
                        absent: true
                        within_ms: 5000
                """
            )
        )
        exp = s.turns[0].expect[1]
        self.assertTrue(exp.absent)
        self.assertEqual(exp.within_ms, 5000)

    def test_absent_rejects_content_checks(self):
        for extra in (
            'eval: "repeats itself"',
            'text_contains: "again"',
            'text_excludes: "x"',
            'text_matches: "x"',
        ):
            with self.assertRaises(ValueError):
                _script(
                    _write(
                        f"""
                        name: bad_absent
                        turns:
                          - user: "x"
                            expect:
                              - event: llm_response
                                absent: true
                                {extra}
                        """
                    )
                )

    def test_absent_must_be_boolean(self):
        with self.assertRaises(ValueError):
            _script(
                _write(
                    """
                    name: bad_absent_type
                    turns:
                      - user: "x"
                        expect:
                          - event: llm_response
                            absent: "yes please"
                    """
                )
            )

    def test_function_call_name_args_shorthand(self):
        """A single function_call uses the ``name:``/``args:`` shorthand."""
        s = _script(
            _write(
                """
                name: one_call
                turns:
                  - user: "weather?"
                    expect:
                      - event: function_call
                        name: get_weather
                        args: {city: Paris}
                """
            )
        )
        self.assertEqual(
            s.turns[0].expect[0].calls,
            [EvalFunctionCall(name="get_weather", args={"city": "Paris"})],
        )

    def test_function_call_calls_list_any_order(self):
        """Multiple calls in a turn go under ``calls:`` (matched in any order)."""
        s = _script(
            _write(
                """
                name: two_calls
                turns:
                  - user: "weather and food?"
                    expect:
                      - event: function_call
                        calls:
                          - get_weather
                          - {name: get_restaurants, args: {city: Paris}}
                """
            )
        )
        self.assertEqual(
            s.turns[0].expect[0].calls,
            [
                EvalFunctionCall(name="get_weather"),
                EvalFunctionCall(name="get_restaurants", args={"city": "Paris"}),
            ],
        )

    def test_bare_function_call_matches_any(self):
        """A bare function_call (no name/calls) matches any single call."""
        s = _script(_write("name: bare\nturns: [{user: hi, expect: [{event: function_call}]}]\n"))
        self.assertEqual(s.turns[0].expect[0].calls, [EvalFunctionCall(name=None)])

    def test_llm_marker_expectation(self):
        s = EvalScriptScenario.load(
            _write(
                """
                name: markers
                turns:
                  - user: "Let me think, hmmm"
                    expect:
                      - event: llm_marker
                        marker: incomplete
                  - user: "Japan."
                    expect:
                      - event: llm_marker
                        marker: complete
                      - event: response
                """
            )
        )
        self.assertEqual(s.turns[0].expect[0].marker, "incomplete")
        self.assertEqual(s.turns[1].expect[0].marker, "complete")
        self.assertTrue(s.needs_marker_events())

    def test_llm_marker_format_fields(self):
        s = EvalScriptScenario.load(
            _write(
                """
                name: markers
                turns:
                  - user: "I'd go to Japan because"
                    expect:
                      - event: llm_marker
                        marker: short
                        marker_first: true
                        markers: 1
                        text_after: false
                """
            )
        )
        exp = s.turns[0].expect[0]
        self.assertEqual((exp.marker_first, exp.markers, exp.text_after), (True, 1, False))
        for bad, message in (
            ("expect: [{event: response, markers: 1}]", "only applies to the 'llm_marker' event"),
            ("expect: [{event: llm_marker, markers: yes}]", "'markers:' must be a int"),
            ("expect: [{event: llm_marker, marker_first: 1}]", "'marker_first:' must be a bool"),
            (
                "expect: [{event: llm_marker, absent: true, text_after: false}]",
                "cannot be combined",
            ),
        ):
            with self.assertRaises(ValueError, msg=bad) as ctx:
                EvalScriptScenario.load(_write(f'name: bad\nturns:\n  - user: "x"\n    {bad}\n'))
            self.assertIn(message, str(ctx.exception))

    def test_metrics_expectation(self):
        s = EvalScriptScenario.load(
            _write(
                """
                name: metrics
                turns:
                  - user: "hello"
                    expect:
                      - event: metrics
                      - event: metrics
                        metric: ttfb
                        processor: STT
                        check_from: turn_start
                """
            )
        )
        bare, filtered = s.turns[0].expect
        self.assertEqual((bare.metric, bare.processor), (None, None))
        self.assertEqual((filtered.metric, filtered.processor), ("ttfb", "STT"))
        for bad, message in (
            ("expect: [{event: response, metric: ttfb}]", "only applies to the 'metrics' event"),
            ("expect: [{event: response, processor: STT}]", "only applies to the 'metrics' event"),
            ("expect: [{event: metrics, metric: 1}]", "'metric:' must be a non-empty string"),
            ("expect: [{event: metrics, absent: true, metric: ttfb}]", "cannot be combined"),
        ):
            with self.assertRaises(ValueError, msg=bad) as ctx:
                EvalScriptScenario.load(_write(f'name: bad\nturns:\n  - user: "x"\n    {bad}\n'))
            self.assertIn(message, str(ctx.exception))

    def test_llm_marker_silent_kind_parsed(self):
        s = _script(
            _write(
                """
                name: silent_marker
                turns:
                  - user: "x"
                    expect: [{event: llm_marker, marker: silent}]
                """
            )
        )
        self.assertEqual(s.turns[0].expect[0].marker, "silent")

    def test_llm_marker_unknown_kind_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            EvalScriptScenario.load(
                _write(
                    """
                    name: bad_marker
                    turns:
                      - user: "x"
                        expect: [{event: llm_marker, marker: done}]
                    """
                )
            )
        self.assertIn("'marker:' must be one of", str(ctx.exception))

    def test_marker_on_other_event_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            EvalScriptScenario.load(
                _write(
                    """
                    name: bad_marker_event
                    turns:
                      - user: "x"
                        expect: [{event: response, marker: complete}]
                    """
                )
            )
        self.assertIn("only applies to the 'llm_marker' event", str(ctx.exception))

    def test_absent_rejects_marker(self):
        with self.assertRaises(ValueError):
            EvalScriptScenario.load(
                _write(
                    """
                    name: absent_marker
                    turns:
                      - user: "x"
                        expect: [{event: llm_marker, absent: true, marker: complete}]
                    """
                )
            )

    def test_send_after_parsed(self):
        s = _script(
            _write(
                """
                name: with_send_after
                turns:
                  - user: "first"
                    expect: [{event: user_stopped_speaking}]
                  - send_after: {event: user_stopped_speaking, delay_ms: 200}
                    user: "second"
                    expect: [{event: user_stopped_speaking}]
                """
            )
        )
        self.assertIsNone(s.turns[0].send_after)
        self.assertIsInstance(s.turns[1].send_after, EvalSendAfter)
        assert s.turns[1].send_after is not None  # for the type checker
        self.assertEqual(s.turns[1].send_after.event, "user_stopped_speaking")
        self.assertEqual(s.turns[1].send_after.delay_ms, 200)

    def test_expect_only_turn(self):
        """A turn without `user:` is observation-only (bot-first scenarios)."""
        s = _script(
            _write(
                """
                name: bot_first
                turns:
                  - expect:
                      - event: llm_response
                """
            )
        )
        self.assertIsNone(s.turns[0].user)
        self.assertEqual(s.turns[0].expect[0].event, "llm_response")

    def test_dtmf_turn_parsed(self):
        s = _script(
            _write(
                """
                name: dtmf
                turns:
                  - dtmf: "123#"
                    expect:
                      - event: user_transcription
                        text_contains: "DTMF: 123#"
                """
            )
        )
        self.assertEqual(s.turns[0].dtmf, "123#")
        self.assertIsNone(s.turns[0].user)

    def test_dtmf_unquoted_int_normalized(self):
        """An unquoted digit sequence parses as int; it's coerced to a string."""
        s = _script(_write("name: dtmf\nturns: [{dtmf: 123}]\n"))
        self.assertEqual(s.turns[0].dtmf, "123")

    def test_dtmf_unquoted_leading_zero_preserved(self):
        """A leading zero must stay literal digits, not be read as YAML octal.

        YAML 1.1 would otherwise parse `012` as octal 10, silently sending the
        wrong keys; the scenario loader resolves only plain decimal as int.
        """
        for seq in ("012", "010", "007", "0420", "000"):
            s = _script(_write(f"name: dtmf\nturns: [{{dtmf: {seq}}}]\n"))
            self.assertEqual(s.turns[0].dtmf, seq)

    def test_dtmf_unquoted_hex_rejected(self):
        """A hex-looking token isn't read as a number; `x` fails validation."""
        with self.assertRaises(ValueError) as cm:
            _script(_write("name: bad\nturns: [{dtmf: 0x10}]\n"))
        self.assertIn("invalid keypad entry", str(cm.exception))

    def test_dtmf_invalid_entry_rejected(self):
        with self.assertRaises(ValueError) as cm:
            _script(_write('name: bad\nturns: [{dtmf: "1A"}]\n'))
        self.assertIn("invalid keypad entry", str(cm.exception))

    def test_dtmf_and_user_mutually_exclusive(self):
        with self.assertRaises(ValueError) as cm:
            _script(_write('name: bad\nturns: [{user: hi, dtmf: "1"}]\n'))
        self.assertIn("one or the other", str(cm.exception))

    def test_send_after_allowed_on_dtmf_turn(self):
        s = _script(
            _write(
                """
                name: bargein
                turns:
                  - dtmf: "0"
                    send_after: {event: llm_started, delay_ms: 300}
                """
            )
        )
        assert s.turns[0].send_after is not None
        self.assertEqual(s.turns[0].send_after.event, "llm_started")

    def test_judge_eval_preserved(self):
        s = _script(
            _write(
                """
                name: with_judge
                judge:
                  eval:
                    service: openai
                    model: gpt-4o-mini
                    endpoint: http://custom-endpoint
                turns:
                  - user: "hi"
                    expect: [{event: user_stopped_speaking}]
                """
            )
        )
        self.assertEqual(
            s.judge,
            {"service": "openai", "model": "gpt-4o-mini", "endpoint": "http://custom-endpoint"},
        )

    def test_judge_block_defaults_to_ollama(self):
        s = _script(
            _write("name: e\nturns: [{user: hi, expect: [{event: user_stopped_speaking}]}]\n")
        )
        self.assertEqual(
            s.judge,
            {"service": "ollama", "model": "gemma4:12b", "extra": {"reasoning_effort": "none"}},
        )

    def test_judge_block_non_mapping_rejected(self):
        with self.assertRaises(ValueError) as cm:
            _script(
                _write(
                    "name: bad\njudge: not_a_mapping\nturns: [{user: hi, expect: [{event: llm_started}]}]\n"
                )
            )
        self.assertIn("'judge:'", str(cm.exception))

    def test_missing_name_field(self):
        with self.assertRaises(ValueError) as cm:
            _script(_write("turns: []\n"))
        self.assertIn("'name:'", str(cm.exception))

    def test_send_after_without_user_rejected(self):
        with self.assertRaises(ValueError) as cm:
            _script(
                _write(
                    """
                    name: bad
                    turns:
                      - send_after: {event: x, delay_ms: 100}
                        expect: [{event: llm_started}]
                    """
                )
            )
        self.assertIn("send_after", str(cm.exception))
        self.assertIn("no 'user:'", str(cm.exception))

    def test_invalid_send_after_delay_rejected(self):
        with self.assertRaises(ValueError) as cm:
            _script(
                _write(
                    """
                    name: bad
                    turns:
                      - send_after: {event: x, delay_ms: -1}
                        user: "y"
                        expect: [{event: llm_started}]
                    """
                )
            )
        self.assertIn("non-negative", str(cm.exception))

    def test_send_after_without_event_is_pure_delay(self):
        s = _script(
            _write(
                """
                name: paced
                turns:
                  - user: "first"
                    expect: [{event: llm_started}]
                  - user: "second"
                    send_after: {delay_ms: 500}
                    expect: [{event: llm_started}]
                """
            )
        )
        assert s.turns[1].send_after is not None
        self.assertIsNone(s.turns[1].send_after.event)
        self.assertEqual(s.turns[1].send_after.delay_ms, 500)

    def test_send_after_without_event_or_delay_rejected(self):
        with self.assertRaises(ValueError) as cm:
            _script(
                _write(
                    "name: bad\n"
                    "turns: [{user: hi, send_after: {delay_ms: 0}, expect: [{event: llm_started}]}]\n"
                )
            )
        self.assertIn("positive 'delay_ms:'", str(cm.exception))

    def test_missing_expect_defaults_to_empty(self):
        """A turn without `expect:` just sends/waits (e.g. paced keypresses)."""
        s = _script(_write("name: ok\nturns: [{user: hi}]\n"))
        self.assertEqual(s.turns[0].expect, [])

    def test_expect_non_list_rejected(self):
        with self.assertRaises(ValueError) as cm:
            _script(_write("name: bad\nturns: [{user: hi, expect: nope}]\n"))
        self.assertIn("expect", str(cm.exception))

    def test_expectation_missing_event_rejected(self):
        with self.assertRaises(ValueError) as cm:
            _script(_write("name: bad\nturns: [{user: hi, expect: [{within_ms: 100}]}]\n"))
        self.assertIn("event", str(cm.exception))

    def test_unknown_event_name_rejected(self):
        # A name nothing emits would be waited out and reported as a timeout,
        # naming the wrong thing, so it is refused at load with the accepted set.
        with self.assertRaises(ValueError) as cm:
            _script(_write("name: bad\nturns: [{user: hi, expect: [{event: respons}]}]\n"))
        message = str(cm.exception)
        self.assertIn("turn #0 expectation #0: unknown event 'respons'", message)
        self.assertIn("accepted: ", message)
        self.assertIn("llm_response", message)

    def test_unknown_event_name_under_absent_rejected(self):
        # An absent: expectation for an unknown name passes without ever
        # looking for the event, so the typo is a check that never ran.
        with self.assertRaises(ValueError) as cm:
            _script(
                _write("name: bad\nturns: [{user: hi, expect: [{event: respons, absent: true}]}]\n")
            )
        self.assertIn("unknown event 'respons'", str(cm.exception))

    def test_each_accepted_event_name_parses(self):
        from pipecat.evals.script import EVENT_NAMES

        # `response` and `tts_response` resolve against the scenario's modality,
        # which the resolution tests cover.
        for name in sorted(EVENT_NAMES - {"response", "tts_response"}):
            with self.subTest(event=name):
                scenario = _script(
                    _write(f"name: t\nturns: [{{user: hi, expect: [{{event: {name}}}]}}]\n")
                )
                self.assertEqual(scenario.turns[0].expect[0].event, name)

    def test_expectation_dataclass_defaults(self):
        """Construct EvalExpectation directly to lock its defaults."""
        e = EvalExpectation(event="foo")
        self.assertIsNone(e.within_ms)
        self.assertIsNone(e.text_contains)
        self.assertIsNone(e.eval)

    def _load_capturing_warnings(self, yaml_text: str) -> tuple[EvalScriptScenario, list[str]]:
        """Parse ``yaml_text``, collecting the warnings the parser logs."""
        warnings: list[str] = []
        handler = logger.add(lambda msg: warnings.append(msg.record["message"]), level="WARNING")
        try:
            return _script(_write(yaml_text)), warnings
        finally:
            logger.remove(handler)

    def test_eval_on_non_bot_event_warns(self):
        """eval: on user-side events produces a parser warning (the user
        transcript is deterministic, so judging it adds cost without signal),
        but the parse succeeds and the field is preserved."""
        s, warnings = self._load_capturing_warnings(
            """
            name: misused_eval
            turns:
              - user: "hi"
                expect:
                  - event: user_stopped_speaking
                    eval: "is a greeting"
            """
        )
        self.assertEqual(s.turns[0].expect[0].eval, "is a greeting")
        self.assertEqual(len(warnings), 1)
        self.assertIn("'eval:' on event 'user_stopped_speaking'", warnings[0])

    def test_eval_on_function_call_is_accepted(self):
        """eval: on a function call judges the matched calls, so it is not a misuse."""
        s, warnings = self._load_capturing_warnings(
            """
            name: judged_call
            turns:
              - user: "suggest a session"
                expect:
                  - event: function_call
                    calls: [{name: submit_session_suggestion}]
                    eval: "the suggestion is about tracing"
            """
        )
        exp = s.turns[0].expect[0]
        self.assertEqual(exp.event, "function_call")
        self.assertEqual(exp.calls, [EvalFunctionCall(name="submit_session_suggestion")])
        self.assertEqual(exp.eval, "the suggestion is about tracing")
        self.assertEqual(warnings, [])

    def test_eval_on_a_stopped_call_is_rejected(self):
        """A stopped call carries no arguments, so there is nothing for a judge to see."""
        with self.assertRaises(ValueError) as ctx:
            _script(
                _write(
                    """
                    name: judged_stop
                    turns:
                      - user: "suggest a session"
                        expect:
                          - event: function_call_stopped
                            calls: [{name: submit_session_suggestion}]
                            eval: "the suggestion is about tracing"
                    """
                )
            )
        self.assertIn("'function_call_stopped'", str(ctx.exception))

    def test_turn_dataclass_construction(self):
        """Direct construction (used by tests / programmatic eval generation)."""
        t = EvalScriptTurn(user="hi", expect=[EvalExpectation(event="x")])
        self.assertEqual(t.user, "hi")
        self.assertIsNone(t.send_after)
        self.assertIsNone(t.image)

    def test_turn_image_resolved_relative_to_scenario(self):
        p = _write(
            "name: t\nturns: [{user: hi, image: pics/cat.jpg, expect: [{event: llm_response}]}]\n"
        )
        s = _script(p)
        self.assertEqual(s.turns[0].image, str((p.parent / "pics/cat.jpg").resolve()))

    def test_turn_image_non_string_rejected(self):
        with self.assertRaises(ValueError) as cm:
            _script(
                _write("name: t\nturns: [{user: hi, image: 5, expect: [{event: llm_started}]}]\n")
            )
        self.assertIn("image", str(cm.exception))

    def test_context_defaults_to_empty(self):
        s = _script(
            _write("name: e\nturns: [{user: hi, expect: [{event: user_stopped_speaking}]}]\n")
        )
        self.assertEqual(s.context, [])

    def test_context_parsed_as_list(self):
        s = _script(
            _write(
                """
                name: with_context
                context:
                  - role: system
                    content: "You are a helpful assistant."
                turns:
                  - user: hi
                    expect: [{event: user_stopped_speaking}]
                """
            )
        )
        self.assertEqual(len(s.context), 1)
        self.assertEqual(s.context[0]["role"], "system")
        self.assertEqual(s.context[0]["content"], "You are a helpful assistant.")

    def test_context_non_list_rejected(self):
        with self.assertRaises(ValueError) as cm:
            _script(
                _write(
                    "name: bad\ncontext: not_a_list\nturns: [{user: hi, expect: [{event: llm_started}]}]\n"
                )
            )
        self.assertIn("'context:'", str(cm.exception))

    def test_include_resolves_judge_and_user_blocks(self):
        # `judge: !include ...` / `user: !include ...` let scenarios share config.
        # Includes resolve relative to the scenario file's directory, so the
        # fragments are written alongside the scenario.
        d = Path(tempfile.mkdtemp())
        (d / "judge_audio.yaml").write_text(
            "modality: audio\n"
            "eval: {service: ollama, model: llama3:latest}\n"
            "transcription: {service: whisper, model: base}\n",
            encoding="utf-8",
        )
        (d / "user_audio.yaml").write_text(
            "modality: audio\nspeech: {service: kokoro, voice: af_heart}\n", encoding="utf-8"
        )
        scenario = d / "math.yaml"
        scenario.write_text(
            "name: math\n"
            "user: !include user_audio.yaml\n"
            "judge: !include judge_audio.yaml\n"
            "turns: [{user: hi, expect: [{event: response, eval: ok}]}]\n",
            encoding="utf-8",
        )

        s = _script(scenario)
        self.assertTrue(s.bot_audio)
        self.assertEqual(s.transcriber, {"service": "whisper", "model": "base"})
        self.assertEqual(s.judge, {"service": "ollama", "model": "llama3:latest"})
        self.assertTrue(s.user_audio)
        self.assertEqual(s.user_speech, {"service": "kokoro", "voice": "af_heart"})

    def test_stop_on_failure_defaults_true(self):
        s = _script(_write("name: a\nturns: [{user: hi, expect: [{event: llm_response}]}]\n"))
        self.assertTrue(s.stop_on_failure)

    def test_stop_on_failure_false(self):
        s = _script(
            _write(
                "name: a\n"
                "stop_on_failure: false\n"
                "turns: [{user: hi, expect: [{event: llm_response}]}]\n"
            )
        )
        self.assertFalse(s.stop_on_failure)


class TestTurnAudioFile(unittest.TestCase):
    """A turn can name an audio file to play instead of synthesizing its text."""

    AUDIO_USER = "user:\n  modality: audio\n  speech: {service: kokoro, voice: af_heart}\n"

    def test_audio_path_resolves_against_the_scenario(self):
        d = Path(tempfile.mkdtemp())
        (d / "clips").mkdir()
        (d / "clips" / "hi.wav").write_bytes(b"")
        scenario = d / "s.yaml"
        scenario.write_text(
            "name: a\n" + self.AUDIO_USER + "turns: [{user: hi, audio: clips/hi.wav}]\n",
            encoding="utf-8",
        )

        s = _script(scenario)
        self.assertEqual(s.turns[0].audio, str((d / "clips" / "hi.wav").resolve()))
        # The text stays the turn's input for the judge and text_contains.
        self.assertEqual(s.turns[0].user, "hi")

    def test_audio_without_user_is_rejected(self):
        with self.assertRaises(ValueError) as cm:
            _script(_write("name: a\n" + self.AUDIO_USER + "turns: [{audio: hi.wav}]\n"))
        self.assertIn("no 'user:'", str(cm.exception))

    def test_audio_with_dtmf_is_rejected(self):
        with self.assertRaises(ValueError) as cm:
            _script(
                _write(
                    "name: a\n"
                    + self.AUDIO_USER
                    + 'turns: [{user: hi, audio: hi.wav, dtmf: "1"}]\n'
                )
            )
        self.assertIn("one or the other", str(cm.exception))

    def test_audio_needs_audio_modality(self):
        with self.assertRaises(ValueError) as cm:
            _script(_write("name: a\nturns: [{user: hi, audio: hi.wav}]\n"))
        self.assertIn("text modality", str(cm.exception))

    def test_audio_must_be_a_path(self):
        with self.assertRaises(ValueError) as cm:
            _script(_write("name: a\n" + self.AUDIO_USER + "turns: [{user: hi, audio: 3}]\n"))
        self.assertIn("must be a path string", str(cm.exception))

    def test_file_only_scenario_needs_no_speech_config(self):
        # Nothing is synthesized, so the scenario should not have to name a TTS
        # (building one loads a model for no reason).
        d = Path(tempfile.mkdtemp())
        (d / "hi.wav").write_bytes(b"")
        scenario = d / "s.yaml"
        scenario.write_text(
            "name: a\nuser: {modality: audio}\nturns: [{user: hi, audio: hi.wav}]\n",
            encoding="utf-8",
        )

        s = _script(scenario)
        self.assertTrue(s.user_audio)
        self.assertIsNone(s.user_speech)

    def test_a_synthesized_turn_still_needs_speech(self):
        with self.assertRaises(ValueError) as cm:
            _script(
                _write(
                    "name: a\nuser: {modality: audio}\n"
                    "turns: [{user: recorded, audio: hi.wav}, {user: synthesized}]\n"
                )
            )
        self.assertIn("turn(s) [1]", str(cm.exception))


class TestDeprecatedTriggerDisconnect(unittest.TestCase):
    def test_the_field_is_deprecated_and_still_read(self):
        path = _write("name: t\ntrigger_disconnect: true\nturns: [{user: hi}]\n")
        with self.assertWarns(DeprecationWarning) as cm:
            scenario = _script(path)
        self.assertTrue(scenario.trigger_disconnect)
        self.assertIn("`trigger_disconnect:`", str(cm.warning))

    def test_a_scenario_without_it_does_not_warn(self):
        path = _write("name: t\nturns: [{user: hi}]\n")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            scenario = _script(path)
        self.assertFalse(scenario.trigger_disconnect)
        self.assertEqual([w for w in caught if "trigger_disconnect" in str(w.message)], [])


if __name__ == "__main__":
    unittest.main()


class TestCheckFrom(unittest.TestCase):
    """The ``check_from:`` key on an expectation."""

    def _turns(self, expectation: str):
        return (
            "name: g\nscenarios:\n  - name: a\n    turns:\n      - user: hi\n"
            f"        expect:\n          - {expectation}\n"
        )

    def test_defaults_to_previous(self):
        scenario = EvalScenarioFile.load(_write(self._turns("{event: response}"))).scenarios[0]
        self.assertEqual(scenario.turns[0].expect[0].check_from, "previous")

    def test_turn_start_is_accepted(self):
        scenario = EvalScenarioFile.load(
            _write(self._turns("{event: response, check_from: turn_start}"))
        ).scenarios[0]
        self.assertEqual(scenario.turns[0].expect[0].check_from, "turn_start")

    def test_other_values_are_rejected(self):
        with self.assertRaises(ValueError) as cm:
            EvalScenarioFile.load(_write(self._turns("{event: response, check_from: later}")))
        self.assertIn("'check_from:' must be one of previous, turn_start", str(cm.exception))

    def test_not_combined_with_absent(self):
        with self.assertRaises(ValueError) as cm:
            EvalScenarioFile.load(
                _write(self._turns("{event: response, absent: true, check_from: turn_start}"))
            )
        self.assertIn("cannot be combined with 'check_from'", str(cm.exception))


CLIENT_FUNCTIONS = """
name: client
client_functions:
  get_local_time:
    result: {time: "4:17 PM"}
    delay_ms: 500

scenarios:
  - name: scripted
    turns:
      - user: "What time is it?"
  - name: simulated
    persona: "A traveler."
    goal: "Find out the local time."
    success: "the bot said it is 4:17 PM"
  - name: own_answer
    client_functions:
      get_location: {result: "Lisbon"}
    turns:
      - user: "Where am I?"
"""


class TestClientFunctions(unittest.TestCase):
    """The ``client_functions:`` key, on either kind of scenario."""

    def _load(self, client_functions: str) -> EvalScriptScenario:
        scenario = EvalScenarioFile.load(
            _write(
                f"name: g\nclient_functions: {client_functions}\n"
                "scenarios:\n  - name: a\n    turns: [{user: hi}]\n"
            )
        ).scenarios[0]
        assert isinstance(scenario, EvalScriptScenario)
        return scenario

    def test_both_kinds_take_the_files_client_functions(self):
        scenarios = EvalScenarioFile.load(_write(CLIENT_FUNCTIONS))
        expected = {"get_local_time": EvalClientFunction(result={"time": "4:17 PM"}, delay_ms=500)}
        script, simulation = scenarios["client/scripted"], scenarios["client/simulated"]
        assert isinstance(script, EvalScriptScenario)
        assert isinstance(simulation, EvalSimulationScenario)
        self.assertEqual(script.client_functions, expected)
        self.assertEqual(simulation.client_functions, expected)

    def test_a_scenarios_own_client_functions_replace_the_files(self):
        scenario = EvalScenarioFile.load(_write(CLIENT_FUNCTIONS))["client/own_answer"]
        assert isinstance(scenario, EvalScriptScenario)
        self.assertEqual(
            scenario.client_functions, {"get_location": EvalClientFunction(result="Lisbon")}
        )

    def test_none_by_default(self):
        self.assertEqual(self._load("null").client_functions, {})

    def test_a_function_needs_a_result(self):
        with self.assertRaises(ValueError) as cm:
            self._load("{get_local_time: {delay_ms: 100}}")
        self.assertIn("client function 'get_local_time' needs a 'result:'", str(cm.exception))

    def test_a_result_is_a_mapping_or_a_string(self):
        with self.assertRaises(ValueError) as cm:
            self._load("{get_local_time: {result: [1, 2]}}")
        self.assertIn("'result:' must be a mapping or a string", str(cm.exception))

    def test_a_delay_is_a_non_negative_integer(self):
        for delay in ("-1", "0.5", "true"):
            with self.subTest(delay=delay), self.assertRaises(ValueError) as cm:
                self._load(f"{{get_local_time: {{result: ok, delay_ms: {delay}}}}}")
            self.assertIn("'delay_ms:' must be a non-negative integer", str(cm.exception))

    def test_unknown_keys_are_rejected(self):
        with self.assertRaises(ValueError) as cm:
            self._load("{get_local_time: {result: ok, timeout: 5}}")
        self.assertIn("unknown keys: timeout", str(cm.exception))

    def test_client_functions_must_be_a_mapping(self):
        with self.assertRaises(ValueError) as cm:
            self._load("[get_local_time]")
        self.assertIn("'client_functions:' must map each function's name", str(cm.exception))
