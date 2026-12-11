#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The simulated caller's seed: derived per run, sent to the persona LLM, recorded."""

import dataclasses
import os
import unittest
from pathlib import Path
from unittest import mock

from pipecat.evals.results import EvalSimulationResult
from pipecat.evals.services import llm_service_from_config
from pipecat.evals.session import EvalSessionParams
from pipecat.evals.simulation import (
    EvalSimulationScenario,
    _parse_simulation,
    derive_persona_seed,
)
from pipecat.evals.simulation_session import EvalSimulationSession
from pipecat.evals.suite import _simulation_result_from_dict

_SEEN: list[dict] = []


def _capture(config):
    """A persona LLM factory that records the config it was given."""
    from pipecat.services.openai.llm import OpenAILLMService

    _SEEN.append(dict(config))
    return OpenAILLMService(api_key="test", settings=OpenAILLMService.Settings(model="gpt-4.1"))


class _NoJudge:
    async def close(self):
        pass


def _simulation(**simulator) -> EvalSimulationScenario:
    return EvalSimulationScenario(
        name="capital",
        persona="A curious traveler.",
        goal="Learn the capital of Germany.",
        success="the bot named Berlin",
        simulator={"factory": f"{__name__}._capture", **simulator},
    )


class TestDerivePersonaSeed(unittest.TestCase):
    def test_stable_and_in_range(self):
        seed = derive_persona_seed(7, "book/move", 1)
        self.assertEqual(seed, derive_persona_seed(7, "book/move", 1))
        self.assertTrue(0 <= seed < 2**31)

    def test_each_part_changes_it(self):
        seed = derive_persona_seed(7, "book/move", 1)
        self.assertNotEqual(seed, derive_persona_seed(8, "book/move", 1))
        self.assertNotEqual(seed, derive_persona_seed(7, "book/other", 1))
        self.assertNotEqual(seed, derive_persona_seed(7, "book/move", 2))


class TestSimulatorSeedIsParsed(unittest.TestCase):
    def _data(self, seed):
        return {
            "name": "s",
            "persona": "p",
            "goal": "g",
            "success": "ok",
            "simulator": {"model": "m", "seed": seed},
        }

    def test_an_integer_seed_is_kept(self):
        parsed = _parse_simulation(self._data(3), Path("x.yaml"))
        self.assertEqual(parsed.simulator["seed"], 3)

    def test_anything_else_is_refused(self):
        for bad in ("3", 1.5, True):
            with self.assertRaisesRegex(ValueError, "simulator.seed"):
                _parse_simulation(self._data(bad), Path("x.yaml"))


class TestTheSessionSeedsThePersona(unittest.TestCase):
    def setUp(self):
        _SEEN.clear()

    def _build(self, scenario, params=None):
        return EvalSimulationSession.from_scenario(
            scenario, "ws://localhost:0", params=params, judge=_NoJudge()
        )

    def test_the_simulators_seed_is_derived_with_the_attempt(self):
        session = self._build(_simulation(seed=7), EvalSessionParams(attempt=2))
        expected = derive_persona_seed(7, "capital", 2)
        self.assertEqual(_SEEN[-1]["seed"], expected)
        self.assertEqual(session._driver._persona_seed, expected)

    def test_params_override_the_simulators_seed(self):
        self._build(_simulation(seed=7), EvalSessionParams(persona_seed=11))
        self.assertEqual(_SEEN[-1]["seed"], derive_persona_seed(11, "capital", 1))

    def test_unseeded_by_default(self):
        session = self._build(_simulation())
        self.assertNotIn("seed", _SEEN[-1])
        self.assertIsNone(session._driver._persona_seed)


class TestBuiltInServicesSendTheSeed(unittest.TestCase):
    @mock.patch.dict(os.environ, {"OPENAI_API_KEY": "test"})
    def test_openai(self):
        llm = llm_service_from_config(
            {"service": "openai", "model": "gpt-4.1", "extra": {"temperature": 1.0}, "seed": 5},
            where="simulator",
        )
        self.assertEqual(llm._settings.extra, {"temperature": 1.0, "seed": 5})

    def test_ollama(self):
        llm = llm_service_from_config({"model": "m", "seed": 5}, where="simulator")
        self.assertEqual(llm._settings.extra, {"seed": 5})


class TestTheSeedIsRecorded(unittest.TestCase):
    def test_it_survives_the_workers_round_trip(self):
        result = EvalSimulationResult(simulation_name="s", succeeded=True, persona_seed=42)
        back = _simulation_result_from_dict(dataclasses.asdict(result))
        self.assertEqual(back.persona_seed, 42)


if __name__ == "__main__":
    unittest.main()
