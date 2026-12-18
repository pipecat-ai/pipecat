#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The simulated caller's seed: derived per run, sent to the persona LLM, recorded."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

from pipecat.evals.scenario import EvalScenarioFile
from pipecat.evals.services import llm_service_from_config
from pipecat.evals.session import EvalSessionParams
from pipecat.evals.simulation import EvalSimulationScenario, derive_persona_seed
from pipecat.evals.simulation_session import EvalSimulationSession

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
    def _load(self, seed) -> EvalSimulationScenario:
        data = {
            "name": "f",
            "scenarios": [
                {
                    "name": "s",
                    "persona": "p",
                    "goal": "g",
                    "success": "ok",
                    "simulator": {"model": "m", "seed": seed},
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.yaml"
            path.write_text(yaml.safe_dump(data))
            [scenario] = EvalScenarioFile.load(path).scenarios
        assert isinstance(scenario, EvalSimulationScenario)
        return scenario

    def test_an_integer_seed_is_kept(self):
        self.assertEqual(self._load(3).simulator["seed"], 3)

    def test_anything_else_is_refused(self):
        for bad in ("3", 1.5, True):
            with self.assertRaisesRegex(ValueError, "simulator.seed"):
                self._load(bad)


class TestTheSessionSeedsThePersona(unittest.IsolatedAsyncioTestCase):
    """The persona LLM is built with the derived seed, and the result records it."""

    def setUp(self):
        _SEEN.clear()

    def _build(self, scenario, **params):
        # Nothing listens on port 0, so a run ends at once as a connect failure.
        params = EvalSessionParams(connect_timeout_s=0.1, **params)
        return EvalSimulationSession.from_scenario(
            scenario, "ws://localhost:0", params=params, judge=_NoJudge()
        )

    async def test_the_simulators_seed_is_derived_with_the_attempt(self):
        session = self._build(_simulation(seed=7), attempt=2)
        expected = derive_persona_seed(7, "capital", 2)
        self.assertEqual(_SEEN[-1]["seed"], expected)
        result = await session.run()
        self.assertEqual(result.persona_seed, expected)

    def test_params_override_the_simulators_seed(self):
        self._build(_simulation(seed=7), persona_seed=11)
        self.assertEqual(_SEEN[-1]["seed"], derive_persona_seed(11, "capital", 1))

    async def test_unseeded_by_default(self):
        session = self._build(_simulation())
        self.assertNotIn("seed", _SEEN[-1])
        result = await session.run()
        self.assertIsNone(result.persona_seed)


class TestBuiltInServicesSendTheSeed(unittest.TestCase):
    @mock.patch.dict(os.environ, {"OPENAI_API_KEY": "test"})
    def test_openai(self):
        llm = llm_service_from_config(
            {"service": "openai", "model": "gpt-4.1", "extra": {"temperature": 1.0}, "seed": 5},
            where="simulator",
        )
        self.assertEqual(llm.settings.extra, {"temperature": 1.0, "seed": 5})

    def test_ollama(self):
        llm = llm_service_from_config({"model": "m", "seed": 5}, where="simulator")
        self.assertEqual(llm.settings.extra, {"seed": 5})


if __name__ == "__main__":
    unittest.main()
