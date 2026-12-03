#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, PropertyMock

from loguru import logger

from pipecat.flows import (
    NO_RESPONSE,
    TRANSITION_IN_YAML,
    ConsolidatedFunctionResult,
    ContextStrategy,
    ContextStrategyConfig,
    Flow,
    FlowConfig,
    FlowError,
    FlowManager,
    FlowReferenceError,
    FlowsFunctionSchema,
    NodeConfig,
    NodeEntered,
    flows_tool_options,
)
from pipecat.frames.frames import BotStoppedSpeakingFrame, LLMUpdateSettingsFrame
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.openai.llm import OpenAILLMService
from tests.flows_test_helpers import (
    get_advertised_tool_handlers,
    get_advertised_tools,
    get_queued_tts_speak_frames,
    make_mock_worker,
)

# --- A handlers module, as an application would write it ---


async def choose_pizza(flow_manager):
    """User wants to order pizza."""
    return None, TRANSITION_IN_YAML


@flows_tool_options(cancel_on_interruption=True, timeout_secs=12)
async def select_pizza_order(flow_manager, size: str, pizza_type: str):
    """Record the pizza order details.

    Args:
        size (str): One of "small", "medium", or "large".
        pizza_type (str): The kind of pizza.
    """
    flow_manager.state["order"] = {"size": size, "pizza_type": pizza_type}
    return {"size": size, "type": pizza_type, "status": "ok"}, TRANSITION_IN_YAML


async def report(flow_manager, status: str):
    """Report a status the config can branch on.

    Args:
        status (str): The status to report.
    """
    return {"status": status}, TRANSITION_IN_YAML


async def report_flag(flow_manager, flag: bool):
    """Report a boolean the config can branch on.

    Args:
        flag (bool): The flag to report.
    """
    return {"flag": flag}, TRANSITION_IN_YAML


async def get_delivery_estimate(flow_manager):
    """Get a delivery estimate."""
    return {"time": "30 minutes"}, TRANSITION_IN_YAML


async def stay_quiet(flow_manager):
    """Do work without prompting a bot response."""
    return {"ok": True}, NO_RESPONSE


async def returns_none(flow_manager):
    """Break the contract with None as the next node."""
    return {"ok": True}, None


async def report_flag_int(flow_manager, code: int):
    """Report an integer the config can branch on.

    Args:
        code (int): The code to report.
    """
    return {"code": code}, TRANSITION_IN_YAML


async def returns_bare(flow_manager):
    """Return a bare result."""
    return {"ok": True}


async def returns_nothing(flow_manager):
    """Return no result."""


async def returns_no_response(flow_manager):
    """Return the NO_RESPONSE sentinel alone."""
    return NO_RESPONSE


async def returns_transition_in_yaml(flow_manager):
    """Return the TRANSITION_IN_YAML sentinel alone."""
    return TRANSITION_IN_YAML


async def returns_pair(flow_manager):
    """Break the contract with a bare two-item tuple result."""
    return 51.5, -0.12


async def returns_node(flow_manager):
    """Break the contract with a node."""
    return None, {"task_messages": []}


async def returns_name(flow_manager):
    """Break the contract with a node name."""
    return None, "confirm"


async def returns_non_mapping(flow_manager):
    """Return a result a branch cannot read."""
    return "sold out", TRANSITION_IN_YAML


async def annotated_for_hand_built(flow_manager) -> tuple[None, NodeConfig]:
    """A tool annotated as choosing its own node."""
    return None, TRANSITION_IN_YAML


async def annotated_optional_node(flow_manager) -> tuple[None, NodeConfig | None]:
    """A tool whose annotation admits None as the next node."""
    return None, TRANSITION_IN_YAML


async def annotated_consolidated(flow_manager) -> ConsolidatedFunctionResult:
    """A tool annotated with the consolidated-result alias."""
    return None, TRANSITION_IN_YAML


def not_async(flow_manager):
    """Not a coroutine."""
    return None, TRANSITION_IN_YAML


async def wrong_first_param(fm):
    """Wrong first parameter name."""
    return None, TRANSITION_IN_YAML


kitchen_checks: list[dict] = []


async def check_kitchen_status(action: dict, flow_manager) -> None:
    """Pre-action handler."""
    kitchen_checks.append(action)


NOT_A_TOOL = "just a constant"

TOOLS = SimpleNamespace(**{k: v for k, v in globals().items() if not k.startswith("_")})


def config(**overrides) -> FlowConfig:
    data = {
        "initial_node": "initial",
        "nodes": {
            "initial": {
                "role_message": "You work for {{ restaurant }}.",
                "task_messages": [{"role": "developer", "content": "Greet the {{ caller }}."}],
                "pre_actions": [{"type": "function", "handler": "check_kitchen_status"}],
                "functions": [{"name": "choose_pizza", "transition_to": "pizza"}],
            },
            "pizza": {
                "task_messages": [{"role": "developer", "content": "Take the order."}],
                "context_strategy": "reset",
                "respond_immediately": False,
                "functions": [{"name": "select_pizza_order", "transition_to": "confirm"}],
                "post_actions": [{"type": "tts_say", "text": "Thanks, {{ caller }}!"}],
            },
            "confirm": {
                "task_messages": [{"role": "developer", "content": "Confirm."}],
            },
        },
        "global_functions": [{"name": "get_delivery_estimate"}],
    }
    data.update(overrides)
    return FlowConfig.model_validate(data)


def single_node(function: dict, **node_extras) -> FlowConfig:
    """A config with one node offering one function, plus a 'next' node."""
    return FlowConfig.model_validate(
        {
            "initial_node": "a",
            "nodes": {
                "a": {
                    "task_messages": [{"role": "developer", "content": "a"}],
                    "functions": [function],
                    **node_extras,
                },
                "next": {"task_messages": [{"role": "developer", "content": "next"}]},
                "other": {"task_messages": [{"role": "developer", "content": "other"}]},
            },
        }
    )


def make_flow(cfg: FlowConfig, handlers=TOOLS) -> Flow:
    return Flow(cfg, handlers=handlers)


class TestConstruction(unittest.TestCase):
    def test_flow_keeps_its_config(self):
        cfg = config()
        flow = make_flow(cfg)
        self.assertIsInstance(flow, Flow)
        self.assertIs(flow.config, cfg)

    def test_handlers_from_mapping(self):
        mapping = {
            "choose_pizza": choose_pizza,
            "select_pizza_order": select_pizza_order,
            "get_delivery_estimate": get_delivery_estimate,
            "check_kitchen_status": check_kitchen_status,
            "unrelated": 42,
        }
        flow = make_flow(config(), handlers=mapping)
        self.assertEqual(flow.initial_node["functions"][0].name, "choose_pizza")

    def test_handlers_from_a_sequence_of_namespaces(self):
        shared = {"choose_pizza": choose_pizza, "get_delivery_estimate": get_delivery_estimate}
        actions = SimpleNamespace(check_kitchen_status=check_kitchen_status)
        flow = make_flow(config(), handlers=[shared, actions, TOOLS])
        self.assertEqual(flow.node("initial")["pre_actions"][0]["handler"], check_kitchen_status)
        self.assertEqual(flow.node("pizza")["functions"][0].name, "select_pizza_order")

    def test_schema_carries_the_configured_name(self):
        cfg = FlowConfig.model_validate(
            {
                "initial_node": "a",
                "nodes": {
                    "a": {
                        "task_messages": [{"role": "developer", "content": "a"}],
                        "functions": [
                            {"name": "accept", "transition_to": "next"},
                            {"name": "reject", "transition_to": "other"},
                        ],
                    },
                    "next": {"task_messages": [{"role": "developer", "content": "n"}]},
                    "other": {"task_messages": [{"role": "developer", "content": "o"}]},
                },
            }
        )
        flow = make_flow(cfg, handlers={"accept": choose_pizza, "reject": choose_pizza})
        names = [f.name for f in flow.node("a")["functions"]]
        self.assertEqual(names, ["accept", "reject"])

    def test_same_callable_in_two_namespaces_is_not_ambiguous(self):
        flow = make_flow(
            single_node({"name": "choose_pizza"}), handlers=[{"choose_pizza": choose_pizza}, TOOLS]
        )
        self.assertEqual(flow.node("a")["functions"][0].name, "choose_pizza")

    def test_name_in_two_namespaces_is_ambiguous(self):
        async def choose_pizza_override(flow_manager):
            """Override."""
            return None, TRANSITION_IN_YAML

        with self.assertRaises(FlowReferenceError) as cm:
            make_flow(
                single_node({"name": "choose_pizza"}),
                handlers=[{"choose_pizza": choose_pizza_override}, TOOLS],
            )
        problem = cm.exception.problems[0]
        self.assertEqual(problem.code, "ambiguous_tool")
        self.assertEqual(problem.function, "choose_pizza")
        self.assertIn(
            "tool 'choose_pizza' is defined in more than one of the handlers", problem.message
        )
        self.assertIn("handlers[0]", problem.message)
        self.assertIn("handlers[1]", problem.message)

    def test_handler_in_two_namespaces_is_ambiguous(self):
        async def other_status(action, flow_manager):
            pass

        with self.assertRaises(FlowReferenceError) as cm:
            make_flow(config(), handlers=[TOOLS, {"check_kitchen_status": other_status}])
        self.assertEqual(cm.exception.problems[0].code, "ambiguous_handler")

    def test_missing_across_every_namespace(self):
        with self.assertRaises(FlowError) as cm:
            make_flow(single_node({"name": "no_such_tool"}), handlers=[{}, SimpleNamespace()])
        self.assertIn("references tool 'no_such_tool'", str(cm.exception))

    def test_transition_only_function_needs_no_tool(self):
        cfg = single_node(
            {
                "name": "start_over",
                "transition_only": True,
                "description": "Start over at {{ restaurant }}.",
                "transition_to": "next",
            }
        )
        flow = make_flow(cfg, handlers={})
        schema = flow.node("a")["functions"][0]
        self.assertEqual(schema.name, "start_over")
        self.assertEqual(schema.description, "Start over at {{ restaurant }}.")
        self.assertEqual(schema.properties, {})
        self.assertEqual(schema.required, [])

    def test_missing_tool(self):
        cfg = single_node({"name": "no_such_tool"})
        with self.assertRaises(FlowError) as cm:
            make_flow(cfg)
        self.assertIn("node 'a' references tool 'no_such_tool'", str(cm.exception))

    def test_missing_global_tool(self):
        cfg = config(global_functions=[{"name": "no_such_tool"}])
        with self.assertRaises(FlowError) as cm:
            make_flow(cfg)
        self.assertIn("global_functions references tool 'no_such_tool'", str(cm.exception))

    def test_missing_action_handler(self):
        cfg = single_node(
            {"name": "choose_pizza"},
            pre_actions=[{"type": "function", "handler": "no_such_handler"}],
        )
        with self.assertRaises(FlowError) as cm:
            make_flow(cfg)
        self.assertIn("pre_actions references action handler 'no_such_handler'", str(cm.exception))

    def test_non_callable_reference(self):
        with self.assertRaises(FlowError) as cm:
            make_flow(single_node({"name": "NOT_A_TOOL"}))
        self.assertIn("is not callable", str(cm.exception))

    def test_invalid_direct_function_not_async(self):
        with self.assertRaises(FlowError) as cm:
            make_flow(single_node({"name": "not_async"}))
        self.assertIn("not a valid direct function", str(cm.exception))
        self.assertIn("must be async", str(cm.exception))

    def test_invalid_direct_function_first_param(self):
        with self.assertRaises(FlowError) as cm:
            make_flow(single_node({"name": "wrong_first_param"}))
        self.assertIn("flow_manager", str(cm.exception))

    def test_every_problem_is_reported_together(self):
        cfg = single_node(
            {"name": "no_such_tool"},
            pre_actions=[{"type": "function", "handler": "no_such_handler"}],
        )
        with self.assertRaises(FlowReferenceError) as cm:
            make_flow(cfg)
        codes = [p.code for p in cm.exception.problems]
        self.assertEqual(codes, ["missing_tool", "missing_handler"])
        self.assertEqual(cm.exception.problems[0].node, "a")
        self.assertEqual(cm.exception.problems[0].function, "no_such_tool")
        self.assertIn("2 problems", str(cm.exception))
        self.assertIn("no_such_handler", str(cm.exception))

    def test_placeholders_are_left_for_the_manager(self):
        initial = make_flow(config()).node("initial")
        self.assertEqual(initial["role_message"], "You work for {{ restaurant }}.")

    def test_annotation_warning(self):
        records = []
        sink = logger.add(lambda m: records.append(m.record["message"]), level="WARNING")
        try:
            make_flow(single_node({"name": "annotated_for_hand_built"}))
        finally:
            logger.remove(sink)
        self.assertTrue(any("annotated as returning a NodeConfig" in r for r in records))

    def test_annotation_warning_for_optional_node_and_alias(self):
        records = []
        sink = logger.add(lambda m: records.append(m.record["message"]), level="WARNING")
        try:
            make_flow(single_node({"name": "annotated_optional_node"}))
            make_flow(single_node({"name": "annotated_consolidated"}))
        finally:
            logger.remove(sink)
        self.assertEqual(sum("annotated as returning a NodeConfig" in r for r in records), 2)

    def setUp(self):
        self.flow = make_flow(config())

    def test_initial_node(self):
        self.assertIs(self.flow.initial_node, self.flow.node("initial"))

    def test_unknown_node(self):
        with self.assertRaises(FlowError):
            self.flow.node("nope")

    def test_node_shape(self):
        pizza = self.flow.node("pizza")
        self.assertEqual(pizza["name"], "pizza")
        self.assertEqual(
            pizza["task_messages"], [{"role": "developer", "content": "Take the order."}]
        )
        self.assertFalse(pizza["respond_immediately"])
        self.assertEqual(
            pizza["context_strategy"], ContextStrategyConfig(strategy=ContextStrategy.RESET)
        )
        self.assertNotIn("role_message", pizza)
        self.assertNotIn("pre_actions", pizza)

        initial = self.flow.node("initial")
        self.assertTrue(initial["respond_immediately"])
        self.assertNotIn("context_strategy", initial)

        confirm = self.flow.node("confirm")
        self.assertNotIn("functions", confirm)

    def test_function_schema_from_direct_function(self):
        schema = self.flow.node("pizza")["functions"][0]
        self.assertIsInstance(schema, FlowsFunctionSchema)
        self.assertEqual(schema.name, "select_pizza_order")
        self.assertEqual(schema.description, "Record the pizza order details.")
        self.assertEqual(set(schema.properties), {"size", "pizza_type"})
        self.assertEqual(
            schema.properties["size"]["description"], 'One of "small", "medium", or "large".'
        )
        self.assertEqual(schema.required, ["size", "pizza_type"])
        self.assertTrue(schema.cancel_on_interruption)
        self.assertEqual(schema.timeout_secs, 12)

    def test_undecorated_tool_defaults(self):
        schema = self.flow.node("initial")["functions"][0]
        self.assertFalse(schema.cancel_on_interruption)
        self.assertIsNone(schema.timeout_secs)

    def test_actions(self):
        pre = self.flow.node("initial")["pre_actions"]
        self.assertEqual(pre, [{"type": "function", "handler": check_kitchen_status}])

    def test_custom_action_handler_resolves_by_name(self):
        flow = make_flow(
            single_node(
                {"name": "choose_pizza"},
                post_actions=[
                    {"type": "notify", "handler": "check_kitchen_status", "channel": "#x"},
                    {"type": "audit"},
                ],
            )
        )
        post = flow.node("a")["post_actions"]
        self.assertEqual(
            post[0], {"type": "notify", "handler": check_kitchen_status, "channel": "#x"}
        )
        self.assertEqual(post[1], {"type": "audit"})

    def test_custom_action_handler_must_exist(self):
        cfg = single_node(
            {"name": "choose_pizza"}, post_actions=[{"type": "notify", "handler": "nope"}]
        )
        with self.assertRaises(FlowError) as cm:
            make_flow(cfg)
        self.assertIn("post_actions references action handler 'nope'", str(cm.exception))
        post = self.flow.node("pizza")["post_actions"]
        self.assertEqual(post, [{"type": "tts_say", "text": "Thanks, {{ caller }}!"}])

    def test_node_metadata(self):
        cfg = config()
        cfg.nodes["pizza"].metadata = {"graph_node": "n2", "node_type": "order"}
        flow = make_flow(cfg)
        self.assertEqual(flow.node("pizza")["metadata"], {"graph_node": "n2", "node_type": "order"})
        self.assertNotIn("metadata", flow.node("initial"))

    def test_function_metadata(self):
        cfg = single_node({"name": "report", "transition_to": "next", "metadata": {"exit": "ok"}})
        cfg.nodes["a"].functions.append(
            FlowConfig.Function(
                name="skip",
                transition_only=True,
                description="Skip ahead.",
                transition_to="other",
                metadata={"exit": "skipped"},
            )
        )
        cfg.nodes["a"].functions.append(FlowConfig.Function(name="stay_quiet"))
        cfg.global_functions.append(
            FlowConfig.Function(name="get_delivery_estimate", metadata={"scope": "global"})
        )
        flow = make_flow(cfg)

        direct, transition_only, plain = flow.node("a")["functions"]
        self.assertEqual(direct.metadata, {"exit": "ok"})
        self.assertEqual(transition_only.metadata, {"exit": "skipped"})
        self.assertIsNone(plain.metadata)
        self.assertEqual(flow.global_functions[0].metadata, {"scope": "global"})

    def test_global_functions(self):
        globals_ = self.flow.global_functions
        self.assertEqual([g.name for g in globals_], ["get_delivery_estimate"])
        self.assertIsNot(globals_, self.flow.global_functions)


class TestCallTimeContract(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.flow_manager = SimpleNamespace(state={})

    async def call(self, flow: Flow, node: str = "a", args: dict | None = None):
        schema = flow.node(node)["functions"][0]
        return await schema.handler(args or {}, self.flow_manager)

    async def test_none_with_transition_uses_config_edge(self):
        flow = make_flow(single_node({"name": "choose_pizza", "transition_to": "next"}))
        result, next_node = await self.call(flow)
        self.assertIsNone(result)
        self.assertIs(next_node, flow.node("next"))

    async def test_transition_only_function_moves_to_its_node(self):
        flow = make_flow(
            single_node(
                {
                    "name": "start_over",
                    "transition_only": True,
                    "description": "Start over.",
                    "transition_to": "next",
                }
            ),
            handlers={},
        )
        result, next_node = await self.call(flow)
        self.assertIsNone(result)
        self.assertIs(next_node, flow.node("next"))

    async def test_none_without_transition_stays(self):
        flow = make_flow(single_node({"name": "get_delivery_estimate"}))
        result, next_node = await self.call(flow)
        self.assertEqual(result, {"time": "30 minutes"})
        self.assertIsNone(next_node)

    async def test_arguments_reach_the_tool(self):
        flow = make_flow(single_node({"name": "select_pizza_order", "transition_to": "next"}))
        result, next_node = await self.call(flow, args={"size": "large", "pizza_type": "cheese"})
        self.assertEqual(result["size"], "large")
        self.assertEqual(self.flow_manager.state["order"]["pizza_type"], "cheese")
        self.assertIs(next_node, flow.node("next"))

    async def test_no_response_passes_through(self):
        flow = make_flow(single_node({"name": "stay_quiet", "transition_to": "next"}))
        result, next_node = await self.call(flow)
        self.assertEqual(result, {"ok": True})
        self.assertIs(next_node, NO_RESPONSE)

    async def test_none_next_node_is_rejected(self):
        flow = make_flow(single_node({"name": "returns_none", "transition_to": "next"}))
        with self.assertRaises(FlowError) as cm:
            await self.call(flow)
        self.assertIn("return (result, TRANSITION_IN_YAML)", str(cm.exception))

    async def test_bare_return_is_read_as_result_or_next(self):
        for name, result, moves in (
            ("returns_bare", {"ok": True}, True),
            ("returns_nothing", None, True),
            ("returns_transition_in_yaml", None, True),
            ("returns_no_response", None, False),
        ):
            with self.subTest(name):
                flow = make_flow(single_node({"name": name, "transition_to": "next"}))
                got, next_node = await self.call(flow)
                self.assertEqual(got, result)
                self.assertIs(next_node, flow.node("next") if moves else NO_RESPONSE)

    async def test_bare_two_item_tuple_is_rejected(self):
        flow = make_flow(single_node({"name": "returns_pair"}))
        with self.assertRaises(FlowError) as cm:
            await self.call(flow)
        self.assertIn("if the result is itself a two-item tuple", str(cm.exception))

    async def test_node_return_is_rejected(self):
        for function in (
            {"name": "returns_node"},
            {"name": "returns_node", "transition_to": "next"},
        ):
            flow = make_flow(single_node(function))
            with self.assertRaises(FlowError) as cm:
                await self.call(flow)
            self.assertIn("return (result, TRANSITION_IN_YAML)", str(cm.exception))

    async def test_name_return_is_rejected(self):
        flow = make_flow(single_node({"name": "returns_name"}))
        with self.assertRaises(FlowError) as cm:
            await self.call(flow)
        self.assertIn("returned node name 'confirm'", str(cm.exception))


class TestBranches(unittest.IsolatedAsyncioTestCase):
    BRANCH = {"field": "status", "cases": {"ok": "next", "sold_out": "other"}}

    def setUp(self):
        self.flow_manager = SimpleNamespace(state={})

    async def branch(self, tool: str, transition_to: dict, args: dict):
        flow = make_flow(single_node({"name": tool, "transition_to": transition_to}))
        schema = flow.node("a")["functions"][0]
        _, next_node = await schema.handler(args, self.flow_manager)
        return flow, next_node

    async def test_case_match(self):
        flow, next_node = await self.branch("report", self.BRANCH, {"status": "sold_out"})
        self.assertIs(next_node, flow.node("other"))

    async def test_default(self):
        flow, next_node = await self.branch(
            "report", {**self.BRANCH, "default": "next"}, {"status": "weird"}
        )
        self.assertIs(next_node, flow.node("next"))

    async def test_no_match_no_default_stays(self):
        _, next_node = await self.branch("report", self.BRANCH, {"status": "weird"})
        self.assertIsNone(next_node)

    async def test_boolean_values_match_boolean_or_string_keys(self):
        for key in (True, "true", "True"):
            flow, next_node = await self.branch(
                "report_flag", {"field": "flag", "cases": {key: "next"}}, {"flag": True}
            )
            self.assertIs(next_node, flow.node("next"), key)
        _, next_node = await self.branch(
            "report_flag", {"field": "flag", "cases": {False: "next"}}, {"flag": True}
        )
        self.assertIsNone(next_node)

    async def test_integer_values_match_integer_or_string_keys(self):
        for key in (7, "7"):
            flow, next_node = await self.branch(
                "report_flag_int", {"field": "code", "cases": {key: "next"}}, {"code": 7}
            )
            self.assertIs(next_node, flow.node("next"), key)

    async def test_missing_field_is_an_error(self):
        with self.assertRaises(FlowError) as cm:
            await self.branch(
                "report", {"field": "missing", "cases": {"x": "next"}}, {"status": "ok"}
            )
        self.assertIn("branches on result field 'missing'", str(cm.exception))

    async def test_non_mapping_result_is_an_error(self):
        with self.assertRaises(FlowError) as cm:
            await self.branch("returns_non_mapping", self.BRANCH, {})
        self.assertIn("has no such field", str(cm.exception))


class TestSavingResults(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.flow_manager = SimpleNamespace(state={})

    async def call(self, function: dict, args: dict | None = None):
        flow = make_flow(single_node(function))
        return await flow.node("a")["functions"][0].handler(args or {}, self.flow_manager)

    async def test_fields_and_the_whole_result_are_kept(self):
        result, _ = await self.call(
            {"name": "report", "save": ["status", "missing"], "save_as": "report"},
            {"status": "booked"},
        )
        self.assertEqual(self.flow_manager.state, {"status": "booked", "report": result})

    async def test_kept_before_the_transition_is_read(self):
        with self.assertRaises(FlowError):
            await self.call(
                {
                    "name": "report",
                    "save": ["status"],
                    "transition_to": {"field": "missing", "cases": {"x": "next"}},
                },
                {"status": "booked"},
            )
        self.assertEqual(self.flow_manager.state, {"status": "booked"})

    async def test_kept_for_a_function_that_stays_quiet(self):
        await self.call({"name": "stay_quiet", "save": ["ok"], "save_as": "quiet"})
        self.assertEqual(self.flow_manager.state, {"ok": True, "quiet": {"ok": True}})

    async def test_a_result_that_is_not_a_mapping_is_kept_whole_only(self):
        await self.call({"name": "returns_non_mapping", "save": ["status"], "save_as": "said"})
        self.assertEqual(self.flow_manager.state, {"said": "sold out"})


def _node(*functions: dict, **extras) -> dict:
    node: dict = {"task_messages": [{"role": "developer", "content": "hi"}], **extras}
    if functions:
        node["functions"] = list(functions)
    return node


def _go(name: str, target: str) -> dict:
    return {"name": name, "transition_only": True, "description": "Go.", "transition_to": target}


def composed(**overrides) -> FlowConfig:
    """A flow that verifies the caller in a subflow, books, and closes in another."""
    data = {
        "initial_node": "start",
        "flows": {
            "verification": {
                "initial_node": "ask",
                "nodes": {
                    "ask": _node(_go("answered", "check"), metadata={"step": "ask"}),
                    "check": _node(
                        {
                            "name": "report_flag",
                            "transition_to": {
                                "field": "flag",
                                "cases": {"true": "return", "false": "ask"},
                            },
                        }
                    ),
                },
            },
            "closing": {
                "initial_node": "anything_else",
                "nodes": {"anything_else": _node(_go("more", "return"))},
            },
        },
        "nodes": {
            "start": _node(_go("begin", "verify")),
            "verify": {"flow": "verification", "return_to": "book"},
            "book": _node(
                {
                    "name": "report",
                    "transition_to": {"field": "status", "cases": {"booked": "goodbye"}},
                }
            ),
            "goodbye": {"flow": "closing", "return_to": "book"},
        },
    }
    data.update(overrides)
    return FlowConfig.model_validate(data)


class TestSubflows(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.flow_manager = SimpleNamespace(state={})

    async def call(self, flow: Flow, node: str, args: dict | None = None) -> NodeConfig | None:
        """The node the first function of ``node`` leads to."""
        schema = flow.node(node)["functions"][0]
        _, next_node = await schema.handler(args or {}, self.flow_manager)
        return next_node

    def test_a_subflow_is_built_under_the_node_that_runs_it(self):
        flow = make_flow(composed())
        for name in ("start", "book", "verify.ask", "verify.check", "goodbye.anything_else"):
            self.assertEqual(flow.node(name)["name"], name)
        self.assertEqual(flow.node("verify.ask")["metadata"], {"step": "ask"})
        with self.assertRaises(FlowError):
            flow.node("ask")
        with self.assertRaises(FlowError):
            flow.node("verification.ask")

    def test_a_subflow_node_names_the_node_that_runs_it(self):
        flow = make_flow(composed())
        self.assertEqual(flow.node("verify.ask")["parent"], "verify")
        self.assertEqual(flow.node("verify.check")["parent"], "verify")
        self.assertEqual(flow.node("goodbye.anything_else")["parent"], "goodbye")
        self.assertNotIn("parent", flow.node("start"))
        self.assertNotIn("parent", flow.node("book"))

    def test_the_node_that_runs_a_subflow_is_its_first_node(self):
        flow = make_flow(composed())
        self.assertIs(flow.node("verify"), flow.node("verify.ask"))
        self.assertIs(flow.node("goodbye"), flow.node("goodbye.anything_else"))

    def test_a_flow_without_subflows_builds_its_own_nodes_only(self):
        cfg = config()
        flow = make_flow(cfg)
        for name in cfg.nodes:
            self.assertEqual(flow.node(name)["name"], name)

    async def test_entering_a_node_that_runs_a_subflow_goes_to_its_first_node(self):
        flow = make_flow(composed())
        self.assertIs(await self.call(flow, "start"), flow.node("verify.ask"))
        self.assertIs(
            await self.call(flow, "book", {"status": "booked"}), flow.node("goodbye.anything_else")
        )

    async def test_targets_inside_a_subflow_stay_inside_it(self):
        flow = make_flow(composed())
        self.assertIs(await self.call(flow, "verify.ask"), flow.node("verify.check"))
        self.assertIs(
            await self.call(flow, "verify.check", {"flag": False}), flow.node("verify.ask")
        )

    async def test_return_goes_to_the_return_to_of_the_node_that_ran_it(self):
        flow = make_flow(composed())
        self.assertIs(await self.call(flow, "verify.check", {"flag": True}), flow.node("book"))
        self.assertIs(await self.call(flow, "goodbye.anything_else"), flow.node("book"))

    async def test_return_to_a_node_that_runs_a_subflow(self):
        cfg = composed()
        cfg.nodes["verify"].return_to = "goodbye"
        flow = make_flow(cfg)
        self.assertIs(
            await self.call(flow, "verify.check", {"flag": True}),
            flow.node("goodbye.anything_else"),
        )

    def test_initial_node_may_run_a_subflow(self):
        flow = make_flow(composed(initial_node="verify"))
        self.assertIs(flow.initial_node, flow.node("verify.ask"))

    async def test_one_subflow_run_by_two_nodes(self):
        cfg = composed()
        cfg.nodes["verify_again"] = FlowConfig.Node(flow="verification", return_to="start")
        flow = make_flow(cfg)

        self.assertIsNot(flow.node("verify.ask"), flow.node("verify_again.ask"))
        self.assertIs(await self.call(flow, "verify.ask"), flow.node("verify.check"))
        self.assertIs(await self.call(flow, "verify_again.ask"), flow.node("verify_again.check"))
        self.assertIs(await self.call(flow, "verify.check", {"flag": True}), flow.node("book"))
        self.assertIs(
            await self.call(flow, "verify_again.check", {"flag": True}), flow.node("start")
        )

    def test_a_subflow_that_never_returns_needs_no_return_to(self):
        cfg = composed()
        cfg.flows["closing"].nodes["anything_else"].functions[0].transition_to = "anything_else"
        cfg.nodes["goodbye"].return_to = None
        flow = make_flow(FlowConfig.model_validate(cfg.model_dump()))
        self.assertEqual(flow.node("goodbye")["name"], "goodbye.anything_else")

    async def test_global_function_may_enter_a_subflow(self):
        flow = make_flow(composed(global_functions=[_go("reverify", "verify")]))
        _, next_node = await flow.global_functions[0].handler({}, self.flow_manager)
        self.assertIs(next_node, flow.node("verify.ask"))

    async def test_a_node_named_return_is_an_ordinary_node_outside_a_subflow(self):
        cfg = single_node(_go("back", "next"))
        cfg.nodes["return"] = cfg.nodes["next"].model_copy()
        cfg.nodes["a"].functions[0].transition_to = "return"
        flow = make_flow(cfg)
        self.assertIs(await self.call(flow, "a"), flow.node("return"))

    def test_problems_in_a_subflow_name_the_built_node(self):
        cfg = composed()
        cfg.flows["verification"].nodes["check"].functions[0].name = "no_such_tool"
        cfg.nodes["book"].functions[0].name = "also_missing"
        cfg.nodes["verify_again"] = FlowConfig.Node(flow="verification", return_to="start")
        with self.assertRaises(FlowReferenceError) as cm:
            make_flow(cfg)
        problems = [(p.code, p.node, p.function) for p in cm.exception.problems]
        self.assertEqual(
            problems,
            [
                ("missing_tool", "verify.check", "no_such_tool"),
                ("missing_tool", "book", "also_missing"),
                ("missing_tool", "verify_again.check", "no_such_tool"),
            ],
        )
        self.assertIn("node 'verify.check' references tool 'no_such_tool'", str(cm.exception))


class TestShippedExamples(unittest.TestCase):
    """Every YAML example under examples/flows/yaml loads and builds."""

    EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "flows" / "yaml"

    def build(self, example: Path) -> Flow:
        spec = importlib.util.spec_from_file_location(
            f"{example.name}_handlers", example / "handlers.py"
        )
        handlers = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(handlers)
        return Flow(FlowConfig.from_file(example / "flow.yaml"), handlers=handlers)

    def test_examples_build(self):
        examples = sorted(p.parent for p in self.EXAMPLES.glob("*/flow.yaml"))
        self.assertGreaterEqual(len(examples), 7)
        for example in examples:
            with self.subTest(example=example.name):
                flow = self.build(example)
                if not flow.config.flows:
                    for name in flow.config.nodes:
                        self.assertEqual(flow.node(name)["name"], name)
                self.assertIn("task_messages", flow.initial_node)

    def test_clinic_appointments_runs_one_subflow_from_two_nodes(self):
        flow = self.build(self.EXAMPLES / "clinic_appointments")
        for name in ("verify_to_book.ask_birth_date", "verify_to_cancel.ask_birth_date"):
            self.assertEqual(flow.node(name)["name"], name)


class TestWithFlowManager(unittest.IsolatedAsyncioTestCase):
    """A configured flow driven through the real FlowManager."""

    async def asyncSetUp(self):
        self.mock_worker = make_mock_worker()
        assistant = MagicMock()
        type(assistant).has_function_calls_in_progress = PropertyMock(return_value=False)
        self.context_aggregator = MagicMock()
        self.context_aggregator.user = MagicMock(return_value=MagicMock())
        self.context_aggregator.assistant = MagicMock(return_value=assistant)
        self.llm = OpenAILLMService(api_key="test-key")
        kitchen_checks.clear()

    def make_manager(self, flow: Flow) -> FlowManager:
        manager = FlowManager(
            worker=self.mock_worker,
            llm=self.llm,
            context_aggregator=self.context_aggregator,
            global_functions=flow.global_functions,
        )
        # What the config's prompts refer to as {{ restaurant }} and {{ caller }}.
        manager.state.update({"restaurant": "Luigi's", "caller": "friend"})
        return manager

    async def invoke(self, name: str, arguments: dict | None = None):
        """Call an advertised tool the way the LLM service would, then let the
        context-updated callback fire so a pending transition executes."""
        handler = get_advertised_tool_handlers(self.mock_worker)[name]
        results = []

        async def result_callback(result, *, properties=None):
            results.append(result)
            if properties is not None and properties.on_context_updated is not None:
                await properties.on_context_updated()

        await handler(
            FunctionCallParams(
                function_name=name,
                tool_call_id="t1",
                arguments=arguments or {},
                llm=self.llm,
                pipeline_worker=self.mock_worker,
                context=None,
                result_callback=result_callback,
            )
        )
        return results[0]

    async def test_configured_flow_end_to_end(self):
        flow = make_flow(config())
        flow_manager = self.make_manager(flow)
        await flow_manager.initialize(flow.initial_node)

        self.assertEqual(flow_manager.current_node, "initial")
        self.assertEqual(len(kitchen_checks), 1)
        self.assertEqual(
            set(get_advertised_tool_handlers(self.mock_worker)),
            {"choose_pizza", "get_delivery_estimate"},
        )

        result = await self.invoke("choose_pizza")
        self.assertEqual(result, {"status": "acknowledged"})
        self.assertEqual(flow_manager.current_node, "pizza")
        self.assertEqual(
            set(get_advertised_tool_handlers(self.mock_worker)),
            {"select_pizza_order", "get_delivery_estimate"},
        )

        result = await self.invoke("select_pizza_order", {"size": "small", "pizza_type": "cheese"})
        self.assertEqual(result["status"], "ok")
        self.assertEqual(flow_manager.state["order"]["size"], "small")
        self.assertEqual(flow_manager.current_node, "confirm")

        result = await self.invoke("get_delivery_estimate")
        self.assertEqual(result, {"time": "30 minutes"})
        self.assertEqual(flow_manager.current_node, "confirm")

    async def test_transition_only_function_through_the_manager(self):
        cfg = config()
        cfg.nodes["confirm"].functions.append(
            FlowConfig.Function(
                name="start_over",
                transition_only=True,
                description="Start the order over.",
                transition_to="initial",
            )
        )
        flow = make_flow(cfg)
        flow_manager = self.make_manager(flow)
        await flow_manager.initialize(flow.node("confirm"))
        self.assertIn("start_over", get_advertised_tool_handlers(self.mock_worker))

        result = await self.invoke("start_over")
        self.assertEqual(result, {"status": "acknowledged"})
        self.assertEqual(flow_manager.current_node, "initial")

    async def test_metadata_stays_out_of_the_llm_context(self):
        cfg = config()
        cfg.nodes["initial"].metadata = {"graph_node": "secret-node-id"}
        cfg.nodes["initial"].functions[0].metadata = {"exit": "secret-exit-id"}
        flow = make_flow(cfg)
        flow_manager = self.make_manager(flow)
        await flow_manager.initialize(flow.initial_node)

        self.assertEqual(flow_manager.current_node, "initial")
        queued = [
            frame for call in self.mock_worker.queue_frames.call_args_list for frame in call.args[0]
        ]
        for frame in queued:
            self.assertNotIn("secret-", repr(vars(frame)))
        for schema in get_advertised_tools(self.mock_worker).standard_tools:
            self.assertNotIn("secret-", repr(schema.to_default_dict()))

    async def test_node_entered_through_a_subflow(self):
        flow = make_flow(composed())
        flow_manager = self.make_manager(flow)
        entered: list[NodeEntered] = []

        @flow_manager.event_handler("on_node_entered")
        async def on_node_entered(flow_manager, event):
            entered.append(event)

        await flow_manager.initialize(flow.initial_node)
        await self.invoke("begin")
        await self.invoke("answered")
        await self.invoke("report_flag", {"flag": False})
        await self.invoke("answered")
        await self.invoke("report_flag", {"flag": True})
        await self.invoke("report", {"status": "booked"})
        await self.invoke("more")

        self.assertEqual(
            [(e.previous_node, e.function, e.node) for e in entered],
            [
                (None, None, "start"),
                ("start", "begin", "verify.ask"),
                ("verify.ask", "answered", "verify.check"),
                ("verify.check", "report_flag", "verify.ask"),
                ("verify.ask", "answered", "verify.check"),
                ("verify.check", "report_flag", "book"),
                ("book", "report", "goodbye.anything_else"),
                ("goodbye.anything_else", "more", "book"),
            ],
        )
        self.assertEqual(entered[1].metadata, {"step": "ask"})
        self.assertEqual(flow_manager.current_node, "book")
        self.assertEqual(
            [e.parent for e in entered],
            [None, "verify", "verify", "verify", "verify", None, "goodbye", None],
        )

    def queued_messages(self) -> list[dict]:
        """Every message the manager has sent to the LLM context so far."""
        messages = []
        for call in self.mock_worker.queue_frames.call_args_list:
            for frame in call.args[0]:
                messages.extend(getattr(frame, "messages", None) or [])
        return messages

    async def test_prompts_render_from_state_on_entry(self):
        flow = make_flow(config())
        flow_manager = self.make_manager(flow)
        flow_manager.state["caller"] = "Ada"
        await flow_manager.initialize(flow.initial_node)

        contents = [m["content"] for m in self.queued_messages()]
        self.assertIn("Greet the Ada.", contents)
        # The flow's own node is untouched; rendering happens on a copy.
        self.assertEqual(
            flow.initial_node["task_messages"][0]["content"], "Greet the {{ caller }}."
        )

    async def test_a_saved_field_fills_the_next_prompt(self):
        cfg = single_node({"name": "report", "save": ["status"], "transition_to": "next"})
        cfg.nodes["next"].task_messages[0].content = "Report that it is {{ status }}."
        flow = make_flow(cfg)
        flow_manager = self.make_manager(flow)
        async with asyncio.timeout(1):
            await flow_manager.initialize(flow.initial_node)
            await self.invoke("report", {"status": "booked"})
        self.assertEqual(flow_manager.current_node, "next")
        self.assertIn("Report that it is booked.", [m["content"] for m in self.queued_messages()])

    async def test_prompts_render_from_mappings_in_state(self):
        flow_manager = self.make_manager(make_flow(config()))
        flow_manager.state["order"] = {"size": "large", "type": "cheese"}
        node: NodeConfig = {
            "task_messages": [
                {"role": "developer", "content": "Confirm the {{ order.size }} pizza."}
            ],
            "role_message": "You work for {{ restaurant }}.",
            "post_actions": [
                {"type": "tts_say", "text": "One {{order.type}} pizza."},
                {"type": "function", "handler": check_kitchen_status},
            ],
            "render_placeholders": True,
        }
        await flow_manager.initialize(node)

        settings = [
            frame
            for call in self.mock_worker.queue_frames.call_args_list
            for frame in call.args[0]
            if isinstance(frame, LLMUpdateSettingsFrame)
        ]
        self.assertEqual(settings[-1].delta.system_instruction, "You work for Luigi's.")
        self.assertIn("Confirm the large pizza.", [m["content"] for m in self.queued_messages()])
        self.assertEqual(
            [f.text for f in get_queued_tts_speak_frames(self.mock_worker)], ["One cheese pizza."]
        )
        self.assertEqual(len(kitchen_checks), 1)

    async def test_backslash_escapes_a_placeholder(self):
        flow_manager = self.make_manager(make_flow(config()))
        node: NodeConfig = {
            "task_messages": [
                {"role": "developer", "content": "Write \\{{ caller }} for {{ caller }}."}
            ],
            "render_placeholders": True,
        }
        await flow_manager.initialize(node)
        self.assertIn(
            "Write {{ caller }} for friend.", [m["content"] for m in self.queued_messages()]
        )

    async def test_missing_state_key_fails_on_entry(self):
        flow = make_flow(config())
        flow_manager = self.make_manager(flow)
        del flow_manager.state["caller"]
        with self.assertRaises(FlowError) as cm:
            await flow_manager.initialize(flow.initial_node)
        self.assertIn("uses '{{ caller }}', which is not in state", str(cm.exception))

    async def test_flow_nodes_render_placeholders(self):
        flow = make_flow(composed())
        self.assertTrue(flow.initial_node["render_placeholders"])
        self.assertTrue(flow.node("verify.ask")["render_placeholders"])

    async def test_python_node_is_sent_as_written(self):
        flow_manager = self.make_manager(make_flow(config()))
        node: NodeConfig = {
            "name": "python",
            "task_messages": [
                {"role": "developer", "content": "Greet {{ caller }} at {{ not_in_state }}."}
            ],
        }
        await flow_manager.initialize(node)

        self.assertEqual(flow_manager.current_node, "python")
        contents = [m["content"] for m in self.queued_messages()]
        self.assertIn("Greet {{ caller }} at {{ not_in_state }}.", contents)

    async def test_python_node_renders_when_asked(self):
        flow_manager = self.make_manager(make_flow(config()))
        node: NodeConfig = {
            "name": "python",
            "task_messages": [{"role": "developer", "content": "Greet {{ caller }}."}],
            "render_placeholders": True,
        }
        await flow_manager.initialize(node)

        contents = [m["content"] for m in self.queued_messages()]
        self.assertIn("Greet friend.", contents)

    async def test_caller_text_in_a_handler_built_node_is_not_rendered(self):
        async def check_availability(args, flow_manager):
            unavailable: NodeConfig = {
                "name": "no_availability",
                "task_messages": [
                    {
                        "role": "developer",
                        "content": f"Apologize that {args['time']} is not available.",
                    }
                ],
            }
            return {"available": False}, unavailable

        booking: NodeConfig = {
            "name": "booking",
            "task_messages": [{"role": "developer", "content": "Ask for a time."}],
            "functions": [
                FlowsFunctionSchema(
                    name="check_availability",
                    description="Check a reservation time.",
                    properties={"time": {"type": "string"}},
                    required=["time"],
                    handler=check_availability,
                )
            ],
        }
        flow_manager = self.make_manager(make_flow(config()))
        flow_manager.state["booking"] = {"card_last4": "4242"}
        await flow_manager.initialize(booking)

        await self.invoke("check_availability", {"time": "{{ booking.card_last4 }}"})

        self.assertEqual(flow_manager.current_node, "no_availability")
        contents = [m["content"] for m in self.queued_messages()]
        self.assertIn("Apologize that {{ booking.card_last4 }} is not available.", contents)
        self.assertFalse(any("4242" in c for c in contents if isinstance(c, str)))

    async def test_entering_a_node_leaves_it_unshared(self):
        for render in (False, True):
            with self.subTest(render_placeholders=render):
                kitchen_checks.clear()
                flow_manager = self.make_manager(make_flow(config()))
                node: NodeConfig = {
                    "name": "shared",
                    "task_messages": [{"role": "developer", "content": "Greet the caller."}],
                    "post_actions": [{"type": "function", "handler": check_kitchen_status}],
                    "respond_immediately": False,
                    "render_placeholders": render,
                }
                await flow_manager.initialize(node)

                message = node["task_messages"][0]
                self.assertFalse(any(m is message for m in self.queued_messages()))
                # Editing the node in place leaves the post-actions deferred on entry as they were.
                action = node["post_actions"][0]
                action["channel"] = "#edited"
                node["post_actions"].append({"type": "function", "handler": check_kitchen_status})
                self.assertEqual(kitchen_checks, [])
                await self.mock_worker.on_frame_reached_downstream(
                    self.mock_worker, BotStoppedSpeakingFrame()
                )
                self.assertEqual(
                    kitchen_checks, [{"type": "function", "handler": check_kitchen_status}]
                )
                self.assertIsNot(kitchen_checks[0], action)

    async def test_contract_violation_reaches_llm_as_error(self):
        flow = make_flow(single_node({"name": "returns_pair"}))
        flow_manager = self.make_manager(flow)
        await flow_manager.initialize(flow.initial_node)

        result = await self.invoke("returns_pair")
        self.assertEqual(result["status"], "error")
        self.assertIn("is read as (result, next node)", result["error"])
        self.assertEqual(flow_manager.current_node, "a")

    async def test_hand_built_flow_rejects_the_yaml_sentinel(self):
        flow_manager = FlowManager(
            worker=self.mock_worker, llm=self.llm, context_aggregator=self.context_aggregator
        )
        await flow_manager.initialize()
        node: NodeConfig = {
            "name": "hand_built",
            "task_messages": [{"role": "developer", "content": "Order."}],
            "functions": [select_pizza_order],
        }
        await flow_manager.set_node_from_config(node)

        result = await self.invoke("select_pizza_order", {"size": "large", "pizza_type": "veg"})
        self.assertEqual(result["status"], "error")
        self.assertIn("TRANSITION_IN_YAML", result["error"])
        self.assertIn("not built from a flow config", result["error"])
        self.assertEqual(flow_manager.current_node, "hand_built")


if __name__ == "__main__":
    unittest.main()
