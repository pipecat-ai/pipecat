#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A voice agent built from plain data, section by section.

The resolver turns class names into instances and secrets into values, gives
each endpoint tool a handler, and passes every other value through to the
agent's sections as they are.
"""

import unittest
from typing import Any
from unittest.mock import patch

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.agents import (
    CascadeServices,
    CascadeVoiceAgent,
    Features,
    FirstTurn,
    Idle,
    Turns,
    Voicemail,
)
from pipecat.classifiers.base_classifier import BaseClassifier
from pipecat.pipeline.llm_switcher import LLMSwitcher
from pipecat.processors.filters.identity_filter import IdentityFilter
from pipecat.services.llm_service import FunctionCallParams, LLMService
from pipecat.services.settings import LLMSettings
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.turns import user_mute, user_turn_strategies

CONFIG: dict[str, Any] = {
    "services": {
        "stt": {"service": "DeepgramFluxSTTService", "settings": {"eot_threshold": 0.7}},
        "llm": [
            {
                "service": "OpenAILLMService",
                "api_key": {"secret": "OPENAI_API_KEY"},
                "settings": {"model": "gpt-4.1"},
            },
            {"service": "DeepgramLLMService"},
        ],
        "tts": {"service": "DeepgramFluxTTSService", "settings": {"voice": "flux-cole-en"}},
    },
    "system_instruction": "You are the front desk of the Lark Hotel.",
    "messages": [],
    "first_turn": {"type": "greeting", "text": "Hi, this is the Lark. How can I help?"},
    "tools": {
        "book_room": {
            "description": "Book a room for the caller.",
            "properties": {"nights": {"type": "integer"}},
            "required": ["nights"],
            "endpoint": {
                "url": "https://api.example.com/bookings",
                "method": "POST",
                "headers": {"Authorization": {"secret": "BOOKINGS_API_TOKEN"}},
            },
            "speak_on_start": "One moment while I book that.",
            "timeout_secs": 30,
        }
    },
    "turns": {
        "strategies": {"strategy": "FilterIncompleteUserTurnStrategies"},
        "mute": [
            {"strategy": "FunctionCallUserMuteStrategy"},
            {"strategy": "MuteUntilFirstBotCompleteUserMuteStrategy"},
        ],
    },
    "features": {
        "voicemail": {"message": "Sorry we missed you."},
        "idle": {"after_secs": 20, "message": "Are you still there?"},
    },
}


class _Transport(BaseTransport):
    def __init__(self):
        super().__init__()
        params = TransportParams(audio_in_enabled=True, audio_out_enabled=True)
        self._input = BaseInputTransport(params)
        self._output = BaseOutputTransport(params)
        self._register_event_handler("on_client_connected")
        self._register_event_handler("on_client_disconnected")

    def input(self):
        return self._input

    def output(self):
        return self._output


class _LLM(LLMService):
    """Stands in for an LLM service class named in the config."""

    def __init__(self, service: str, **kwargs):
        self.config = {"service": service, **kwargs}
        super().__init__(
            settings=LLMSettings(
                model=kwargs.get("settings", {}).get("model"),
                system_instruction=None,
                temperature=None,
                max_tokens=None,
                top_p=None,
                top_k=None,
                frequency_penalty=None,
                presence_penalty=None,
                seed=None,
                filter_incomplete_user_turns=None,
                user_turn_completion_config=None,
            )
        )


class _Service(IdentityFilter):
    """Stands in for an STT or TTS service class named in the config."""

    def __init__(self, service: str, **kwargs):
        super().__init__()
        self.config = {"service": service, **kwargs}


class _Classifier(BaseClassifier):
    async def _ask(self, state, questions, inputs=()):
        raise NotImplementedError


def _secret(value: Any) -> Any:
    if isinstance(value, dict) and set(value) == {"secret"}:
        return f"<{value['secret']}>"
    if isinstance(value, dict):
        return {k: _secret(v) for k, v in value.items()}
    return value


def _service(entry: dict[str, Any], cls: type) -> Any:
    entry = _secret(entry)
    return cls(**entry)


def _services(section: dict[str, Any]) -> CascadeServices:
    def role(value, cls):
        return (
            [_service(e, cls) for e in value] if isinstance(value, list) else _service(value, cls)
        )

    return CascadeServices(
        stt=role(section["stt"], _Service),
        llm=role(section["llm"], _LLM),
        tts=role(section["tts"], _Service),
    )


def _tool(name: str, spec: dict[str, Any]) -> FunctionSchema:
    endpoint = _secret(spec["endpoint"])

    async def handler(params: FunctionCallParams):
        await params.result_callback({"endpoint": endpoint["url"], "arguments": params.arguments})

    return FunctionSchema(
        name=name,
        description=spec["description"],
        properties=spec["properties"],
        required=spec.get("required", []),
        handler=handler,
    )


def _strategy(module, entry: dict[str, Any]):
    entry = dict(entry)
    return getattr(module, entry.pop("strategy"))(**entry)


def _turns(section: dict[str, Any]) -> Turns:
    return Turns(
        strategies=_strategy(user_turn_strategies, section["strategies"]),
        mute=[_strategy(user_mute, m) for m in section.get("mute", [])],
    )


def _features(section: dict[str, Any]) -> Features:
    voicemail = section.get("voicemail")
    idle = section.get("idle")
    return Features(
        voicemail=Voicemail(**voicemail, classifier=_Classifier()) if voicemail else None,
        idle=Idle(**idle) if idle else None,
    )


def build(config: dict[str, Any]) -> CascadeVoiceAgent:
    with patch("pipecat.agents.base_voice_agent.krisp_viva_filter_if_available", return_value=None):
        return CascadeVoiceAgent(
            transport=_Transport(),
            services=_services(config["services"]),
            system_instruction=config.get("system_instruction"),
            messages=config.get("messages"),
            first_turn=FirstTurn(**config["first_turn"]) if "first_turn" in config else None,
            tools=[_tool(name, spec) for name, spec in config.get("tools", {}).items()],
            turns=_turns(config["turns"]) if "turns" in config else None,
            features=_features(config.get("features", {})),
        )


class TestAgentFromData(unittest.TestCase):
    def setUp(self):
        self.agent = build(CONFIG)

    def test_services_keep_their_configuration(self):
        self.assertEqual(self.agent.stt.config["settings"], {"eot_threshold": 0.7})
        self.assertEqual(self.agent.tts.config["settings"], {"voice": "flux-cole-en"})

    def test_a_list_of_llms_is_failover_in_order(self):
        llm = self.agent.llm
        self.assertIsInstance(llm, LLMSwitcher)
        primary, fallback = llm.llms
        self.assertEqual(primary.config["service"], "OpenAILLMService")
        self.assertEqual(primary.config["api_key"], "<OPENAI_API_KEY>")
        self.assertEqual(fallback.config["service"], "DeepgramLLMService")

    def test_system_instruction_reaches_every_llm(self):
        for llm in self.agent.llm.llms:
            self.assertIn("Lark Hotel", llm._settings.system_instruction)

    def test_first_turn(self):
        self.assertEqual(self.agent._first_turn, FirstTurn.greeting(CONFIG["first_turn"]["text"]))

    def test_endpoint_tool_is_in_the_context(self):
        (schema,) = self.agent.context.tools.standard_tools
        self.assertEqual(schema.name, "book_room")
        self.assertEqual(schema.required, ["nights"])
        self.assertIsNotNone(schema.handler)

    def test_turn_strategies_and_mute(self):
        params = self.agent.user_aggregator._params
        self.assertIsInstance(
            params.user_turn_strategies, user_turn_strategies.FilterIncompleteUserTurnStrategies
        )
        self.assertEqual(
            [type(m).__name__ for m in params.user_mute_strategies],
            ["FunctionCallUserMuteStrategy", "MuteUntilFirstBotCompleteUserMuteStrategy"],
        )

    def test_features(self):
        self.assertEqual(self.agent.user_aggregator._params.user_idle_timeout, 20)
        self.assertIsNotNone(self.agent._voicemail)


if __name__ == "__main__":
    unittest.main()
