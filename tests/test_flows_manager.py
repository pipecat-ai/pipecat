#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Test suite for FlowManager functionality.

This module contains tests for the FlowManager class, which handles conversation
flow management across different LLM providers. Tests cover:
- Flow initialization
- State transitions and validation
- Function registration and execution
- Action handling
- Error cases

The tests use unittest.IsolatedAsyncioTestCase for async support and
include mocked dependencies for PipelineTask and LLM services.
"""

import threading
import unittest
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

from pipecat.flows.exceptions import FlowError, FlowInitializationError, FlowTransitionError
from pipecat.flows.manager import FlowManager, NodeConfig
from pipecat.flows.types import (
    NO_RESPONSE,
    TRANSITION_IN_YAML,
    FlowArgs,
    FlowResult,
    FlowsFunctionSchema,
    NodeEntered,
    flows_tool_options,
)
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    LLMContextFrame,
    LLMMessagesAppendFrame,
    LLMMessagesUpdateFrame,
    LLMSetToolsFrame,
    LLMUpdateSettingsFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.processors.frame_processor import FrameDirection
from pipecat.processors.frameworks.rtvi.frames import RTVIFlowNodeEnteredFrame
from pipecat.services.llm_service import (
    FunctionCallFromLLM,
    FunctionCallParams,
    FunctionCallRegistryItem,
    LLMService,
)
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.flows_test_helpers import (
    assert_tts_speak_frames_queued,
    get_advertised_tool_handlers,
    get_advertised_tools,
    make_mock_worker,
)
from tests.frame_processor_helpers import frame_processor_setup


class ToolsLLMService(LLMService):
    """An LLM service that is handed tool sets and shows how it would run a call."""

    async def advertise(self, tools):
        """Advertise ``tools`` in a context frame, as every inference does."""
        await self.process_frame(
            LLMContextFrame(context=LLMContext(tools=tools)), FrameDirection.DOWNSTREAM
        )

    async def registration(self, function_name: str) -> FunctionCallRegistryItem:
        """The registry item a call to ``function_name`` runs with.

        Starts the call, reads it from the calls in flight and cancels it
        before its handler runs.
        """
        await self.run_function_calls(
            [
                FunctionCallFromLLM(
                    function_name=function_name,
                    tool_call_id="probe",
                    arguments={},
                    context=LLMContext(),
                )
            ]
        )
        [call] = self.running_function_calls()
        await self.cancel_function_calls()
        return call.registry_item


class TestFlowManager(unittest.IsolatedAsyncioTestCase):
    """Test suite for FlowManager class.

    Tests functionality of FlowManager including:
    - Flow initialization
    - State transitions
    - Function registration
    - Action execution
    - Error handling
    - Node validation
    """

    async def asyncSetUp(self):
        """Set up test fixtures before each test."""
        self.mock_worker = make_mock_worker()
        self.mock_llm = OpenAILLMService(api_key="test-key")

        # Create mock assistant aggregator with public property only
        self.mock_assistant_aggregator = MagicMock()
        type(self.mock_assistant_aggregator).has_function_calls_in_progress = PropertyMock(
            return_value=False  # Default to no functions in progress
        )

        # Create mock context aggregator
        self.mock_context_aggregator = MagicMock()
        self.mock_context_aggregator.user = MagicMock()
        self.mock_context_aggregator.user.return_value = MagicMock()

        self.mock_context_aggregator.assistant = MagicMock(
            return_value=self.mock_assistant_aggregator
        )

        self.mock_result_callback = AsyncMock()

        # Sample node configurations
        self.sample_node: NodeConfig = {
            "role_message": "You are a helpful test assistant.",
            "task_messages": [{"role": "developer", "content": "Complete the test task."}],
            "functions": [
                FlowsFunctionSchema(
                    name="test_function",
                    description="Test function",
                    properties={},
                    required=[],
                    handler=AsyncMock(return_value={"status": "success"}),
                ),
            ],
        }

    async def invoke(self, name: str, arguments: dict | None = None):
        """Call an advertised tool the way the LLM service would.

        Returns the result and the result properties the tool reported.
        """
        handler = get_advertised_tool_handlers(self.mock_worker)[name]
        results = []

        async def result_callback(result, *, properties=None):
            results.append((result, properties))

        await handler(
            FunctionCallParams(
                function_name=name,
                tool_call_id="id",
                arguments=arguments or {},
                llm=None,
                pipeline_worker=self.mock_worker,
                context=None,
                result_callback=result_callback,
            )
        )
        return results[0]

    async def call_function(self, flow_manager, handler, arguments: dict | None = None):
        """Set a node whose one function runs ``handler``, then call it.

        Returns the result the function reported.
        """
        await flow_manager.set_node_from_config(
            {
                "task_messages": [],
                "functions": [
                    FlowsFunctionSchema(
                        name="probe",
                        description="Probe",
                        properties={},
                        required=[],
                        handler=handler,
                    )
                ],
            }
        )
        result, _ = await self.invoke("probe", arguments)
        return result

    async def test_worker_and_task_arguments(self):
        """Test the worker argument and the deprecated task argument."""
        # worker= is the canonical argument
        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )
        self.assertIs(flow_manager.worker, self.mock_worker)

        # task= still works but is deprecated
        with self.assertWarns(DeprecationWarning):
            flow_manager = FlowManager(
                task=self.mock_worker,
                llm=self.mock_llm,
                context_aggregator=self.mock_context_aggregator,
            )
        self.assertIs(flow_manager.worker, self.mock_worker)

        # The task property still resolves to the worker, but is deprecated
        with self.assertWarns(DeprecationWarning):
            self.assertIs(flow_manager.task, self.mock_worker)

        # Passing both is an error
        with self.assertRaises(ValueError):
            FlowManager(
                worker=self.mock_worker,
                task=self.mock_worker,
                llm=self.mock_llm,
                context_aggregator=self.mock_context_aggregator,
            )

        # Passing neither is an error
        with self.assertRaises(ValueError):
            FlowManager(
                llm=self.mock_llm,
                context_aggregator=self.mock_context_aggregator,
            )

    async def test_flow_initialization(self):
        """Test initialization of flow."""
        # Create mock transition callback
        mock_function = AsyncMock()

        # Initialize flow manager
        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )

        # Create test node
        test_node: NodeConfig = {
            "name": "test",
            "task_messages": [{"role": "developer", "content": "Test message"}],
            "functions": [
                FlowsFunctionSchema(
                    name="test_function",
                    description="Test function",
                    properties={},
                    required=[],
                    handler=mock_function,
                ),
            ],
        }

        # Initialize and set node
        await flow_manager.initialize()
        await flow_manager.set_node_from_config(test_node)

        self.assertFalse(mock_function.called)  # Shouldn't be called until function is used
        self.assertEqual(flow_manager.current_node, "test")

    async def test_function_schema_metadata(self):
        """Metadata is the schema's last field and stays out of the LLM's schema."""
        handler = AsyncMock(return_value={"status": "success"})

        positional = FlowsFunctionSchema("n", "d", {}, [], handler)
        self.assertIs(positional.handler, handler)
        self.assertIsNone(positional.metadata)

        with_options = FlowsFunctionSchema("n", "d", {}, [], handler, True, 5.0)
        self.assertTrue(with_options.cancel_on_interruption)
        self.assertEqual(with_options.timeout_secs, 5.0)
        self.assertIsNone(with_options.metadata)

        schema = FlowsFunctionSchema(
            name="n",
            description="d",
            properties={"size": {"type": "string"}},
            required=["size"],
            handler=handler,
            metadata={"x": 1},
        )
        self.assertEqual(schema.metadata, {"x": 1})
        function_schema = schema.to_function_schema()
        self.assertFalse(hasattr(function_schema, "metadata"))
        self.assertEqual(
            function_schema.to_default_dict(),
            {
                "name": "n",
                "description": "d",
                "parameters": {
                    "type": "object",
                    "properties": {"size": {"type": "string"}},
                    "required": ["size"],
                },
            },
        )

    async def test_node_metadata_passes_through(self):
        """A node with metadata is set as any other, and its tools are advertised without it."""
        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )
        node: NodeConfig = {
            "name": "tagged",
            "metadata": {"graph_node": "n1"},
            "task_messages": [{"role": "developer", "content": "Test message"}],
            "functions": [
                FlowsFunctionSchema(
                    name="test_function",
                    description="Test function",
                    properties={},
                    required=[],
                    handler=AsyncMock(return_value={"status": "success"}),
                    metadata={"exit": "done"},
                ),
            ],
        }

        await flow_manager.initialize(node)

        self.assertEqual(flow_manager.current_node, "tagged")
        (tool,) = get_advertised_tools(self.mock_worker).standard_tools
        self.assertEqual(tool.name, "test_function")
        self.assertFalse(hasattr(tool, "metadata"))

    async def test_node_validation(self):
        """Test node configuration validation."""
        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )
        await flow_manager.initialize()

        # Test missing task_messages
        invalid_config = {"functions": []}
        with self.assertRaises(FlowError) as context:
            await flow_manager.set_node_from_config(invalid_config)
        self.assertIn("missing required 'task_messages' field", str(context.exception))

        # Test valid config
        valid_config = {"name": "test", "task_messages": []}
        await flow_manager.set_node_from_config(valid_config)

        self.assertEqual(flow_manager.current_node, "test")
        self.assertEqual(get_advertised_tool_handlers(self.mock_worker), {})

    async def test_function_registration(self):
        """Test that a node's functions are advertised with a handler for auto-registration."""
        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )
        await flow_manager.initialize()

        # Reset mock to clear initialization calls
        self.mock_worker.queue_frames.reset_mock()

        # Set node with function
        await flow_manager.set_node_from_config(self.sample_node)

        # The tool is advertised carrying its handler, which the LLM service
        # registers when it sees the advertised tools.
        handlers = get_advertised_tool_handlers(self.mock_worker)
        self.assertEqual(set(handlers), {"test_function"})
        self.assertTrue(callable(handlers["test_function"]))

    async def test_action_execution(self):
        """Test execution of pre and post actions."""
        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )
        await flow_manager.initialize()

        # Create node config with actions
        node_with_actions: NodeConfig = {
            "role_message": self.sample_node["role_message"],
            "task_messages": self.sample_node["task_messages"],
            "functions": self.sample_node["functions"],
            "pre_actions": [{"type": "tts_say", "text": "Pre action"}],
            "post_actions": [{"type": "tts_say", "text": "Post action"}],
        }

        # Reset mock to clear initialization calls
        self.mock_worker.queue_frame.reset_mock()

        # Set node with actions
        await flow_manager.set_node_from_config(node_with_actions)

        assert_tts_speak_frames_queued(self.mock_worker, ["Pre action", "Post action"])

    async def test_error_handling(self):
        """Test error handling in flow manager.

        Verifies:
        1. Cannot set node before initialization
        2. Initialization fails properly when the worker queue fails
        3. Node setting fails when the worker queue fails
        """
        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )

        # Test setting node before initialization
        with self.assertRaises(FlowTransitionError):
            await flow_manager.set_node_from_config(self.sample_node)

        # Initialize normally
        await flow_manager.initialize()

        # Test node setting error
        self.mock_worker.queue_frames.side_effect = Exception("Queue error")
        with self.assertRaises(FlowError):
            await flow_manager.set_node_from_config(self.sample_node)

        # Verify flow manager remains initialized despite error
        self.mock_worker.queue_frames.side_effect = None
        await flow_manager.set_node_from_config({"name": "after_error", "task_messages": []})
        self.assertEqual(flow_manager.current_node, "after_error")

    async def test_state_management(self):
        """Test state management across nodes."""
        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )
        await flow_manager.initialize()

        # Set state data
        test_value = "test_value"
        flow_manager.state["test_key"] = test_value

        # Reset mock to clear initialization calls
        self.mock_worker.queue_frames.reset_mock()

        # Verify state persists across node transitions
        await flow_manager.set_node_from_config(self.sample_node)
        self.assertEqual(flow_manager.state["test_key"], test_value)

    async def test_multiple_function_registration(self):
        """Test registration of multiple functions."""
        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )
        await flow_manager.initialize()

        # Create node config with multiple functions
        node_config: NodeConfig = {
            "task_messages": [{"role": "developer", "content": "Test"}],
            "functions": [
                FlowsFunctionSchema(
                    name=f"func_{i}",
                    description=f"Function {i}",
                    properties={},
                    required=[],
                    handler=AsyncMock(return_value={"status": "success"}),
                )
                for i in range(3)
            ],
        }

        await flow_manager.set_node_from_config(node_config)

        # Verify all functions were advertised, each carrying a handler
        handlers = get_advertised_tool_handlers(self.mock_worker)
        self.assertEqual(set(handlers), {"func_0", "func_1", "func_2"})

    async def test_advertised_handlers_register_with_node_call_options(self):
        """Advertised handlers register with each tool's resolved call options.

        The wrapped handler carries the tool's call options (via @tool_options),
        so the LLM service resolves cancel_on_interruption to Flows' default of
        False — not the service's own default of True — and honors explicit
        overrides on both FlowsFunctionSchemas and direct functions.
        """
        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )
        await flow_manager.initialize()

        async def handler(args, flow_manager):
            return {"ok": True}, None

        @flows_tool_options(cancel_on_interruption=True, timeout_secs=7)
        async def direct_tool(flow_manager, city: str):
            """Do a thing.

            Args:
                city: A city.
            """
            return {"ok": True}, None

        await flow_manager.set_node_from_config(
            {
                "task_messages": [{"role": "developer", "content": "Test"}],
                "functions": [
                    FlowsFunctionSchema(
                        name="defaults",
                        description="Uses default call options",
                        properties={},
                        required=[],
                        handler=handler,
                    ),
                    FlowsFunctionSchema(
                        name="overrides",
                        description="Overrides call options",
                        properties={},
                        required=[],
                        handler=handler,
                        cancel_on_interruption=True,
                        timeout_secs=12.5,
                    ),
                    direct_tool,
                ],
            }
        )

        # Advertise the tools to an LLM service, which registers their handlers.
        llm = ToolsLLMService()
        await llm.setup(frame_processor_setup(TaskManager()))
        try:
            await llm.advertise(get_advertised_tools(self.mock_worker))

            # FlowsFunctionSchema default: Flows' False default survives (not the service's True).
            defaults = await llm.registration("defaults")
            self.assertFalse(defaults.cancel_on_interruption)
            self.assertIsNone(defaults.timeout_secs)

            # FlowsFunctionSchema explicit overrides are honored.
            overrides = await llm.registration("overrides")
            self.assertTrue(overrides.cancel_on_interruption)
            self.assertEqual(overrides.timeout_secs, 12.5)

            # A direct function's @flows_tool_options values are honored.
            direct = await llm.registration("direct_tool")
            self.assertTrue(direct.cancel_on_interruption)
            self.assertEqual(direct.timeout_secs, 7)
        finally:
            await llm.cleanup()

    async def test_redeclared_function_rebinds_new_handler(self):
        """Regression: redeclaring a function in a new node must bind the new handler.

        Two adjacent nodes declare ``go`` with different handlers returning
        different next nodes. The handler advertised for ``go`` must reflect
        the latest node's handler, not the first one's.

        See https://github.com/pipecat-ai/pipecat-flows/issues/269.
        """
        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )
        await flow_manager.initialize()

        handler_a_calls = []
        handler_b_calls = []

        async def handler_a(args, flow_manager):
            handler_a_calls.append(args)
            return {"from": "A"}, {
                "task_messages": [{"role": "developer", "content": "menu"}],
                "functions": [],
            }

        async def handler_b(args, flow_manager):
            handler_b_calls.append(args)
            return {"from": "B"}, {
                "task_messages": [{"role": "developer", "content": "home"}],
                "functions": [],
            }

        await flow_manager.set_node_from_config(
            {
                "task_messages": [{"role": "developer", "content": "A"}],
                "functions": [
                    FlowsFunctionSchema(
                        name="go",
                        description="A's go",
                        properties={},
                        required=[],
                        handler=handler_a,
                    ),
                ],
            }
        )
        await flow_manager.set_node_from_config(
            {
                "task_messages": [{"role": "developer", "content": "B"}],
                "functions": [
                    FlowsFunctionSchema(
                        name="go",
                        description="B's go",
                        properties={},
                        required=[],
                        handler=handler_b,
                    ),
                ],
            }
        )

        # After node B, the advertised ``go`` handler must be node B's, not node A's.
        latest_go = get_advertised_tool_handlers(self.mock_worker)["go"]

        async def result_callback(result, *, properties=None):
            pass

        params = FunctionCallParams(
            function_name="go",
            tool_call_id="t1",
            arguments={},
            llm=None,
            pipeline_worker=self.mock_worker,
            context=None,
            result_callback=result_callback,
        )
        await latest_go(params)

        self.assertEqual(len(handler_b_calls), 1, "handler_b should have run")
        self.assertEqual(len(handler_a_calls), 0, "handler_a should NOT have run")

    async def test_initialize_already_initialized(self):
        """Test initializing an already initialized flow manager."""
        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )
        await flow_manager.initialize()

        # Try to initialize again
        with patch("loguru.logger.warning") as mock_logger:
            await flow_manager.initialize()
            mock_logger.assert_called_once()

    async def test_register_action(self):
        """Test registering custom actions."""
        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )

        calls = []

        async def custom_action(action, flow_manager):
            calls.append(action["type"])

        flow_manager.register_action("custom", custom_action)
        await flow_manager.initialize()
        await flow_manager.set_node_from_config(
            {"task_messages": [], "pre_actions": [{"type": "custom"}]}
        )
        self.assertEqual(calls, ["custom"])

    async def test_call_handler_variations(self):
        """Test different handler signature variations."""
        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )
        await flow_manager.initialize()

        # Test handler with args
        async def handler_with_args(args):
            return {"status": "success", "args": args}

        result = await self.call_function(flow_manager, handler_with_args, {"test": "value"})
        self.assertEqual(result["args"]["test"], "value")

        # Test handler without args
        async def handler_no_args():
            return {"status": "success"}

        result = await self.call_function(flow_manager, handler_no_args, {})
        self.assertEqual(result["status"], "success")

        # Test handler with FlowManager parameter (2+ parameters)
        async def handler_with_flow_manager(args, flow_manager_param):
            return {
                "status": "success",
                "has_flow_manager": True,
                "flow_manager": flow_manager_param,  # Return for verification
                "args": args,
            }

        result = await self.call_function(
            flow_manager, handler_with_flow_manager, {"test": "value"}
        )
        self.assertEqual(result["status"], "success")
        self.assertTrue(result["has_flow_manager"])
        self.assertIs(result["flow_manager"], flow_manager)  # Verify it's the same instance
        self.assertTrue(isinstance(result["flow_manager"], FlowManager))
        self.assertEqual(result["args"]["test"], "value")

        # Test instance method handler
        class TestHandlerClass:
            def __init__(self):
                self.instance_data = "test_instance"

            async def instance_method_handler(self, args):
                return {"status": "success", "instance_data": self.instance_data, "args": args}

            async def instance_method_with_flow_manager(self, args, flow_manager_param):
                return {
                    "status": "success",
                    "has_flow_manager": True,
                    "flow_manager": flow_manager_param,  # Return for verification
                    "instance_data": self.instance_data,
                    "args": args,
                }

            @classmethod
            async def class_method_handler(cls, args):
                return {"status": "success", "class_data": "test_class", "args": args}

            @classmethod
            async def class_method_with_flow_manager(cls, args, flow_manager_param):
                return {
                    "status": "success",
                    "has_flow_manager": True,
                    "flow_manager": flow_manager_param,  # Return for verification
                    "class_data": "test_class",
                    "args": args,
                }

        test_instance = TestHandlerClass()

        # Test instance method (1 parameter after self)
        result = await self.call_function(
            flow_manager, test_instance.instance_method_handler, {"test": "value"}
        )
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["instance_data"], "test_instance")
        self.assertEqual(result["args"]["test"], "value")

        # Test instance method with FlowManager (2+ parameters after self)
        result = await self.call_function(
            flow_manager, test_instance.instance_method_with_flow_manager, {"test": "value"}
        )
        self.assertEqual(result["status"], "success")
        self.assertTrue(result["has_flow_manager"])
        self.assertIs(result["flow_manager"], flow_manager)  # Verify it's the same instance
        self.assertEqual(result["instance_data"], "test_instance")
        self.assertEqual(result["args"]["test"], "value")

        # Test classmethod (1 parameter after cls)
        result = await self.call_function(
            flow_manager, TestHandlerClass.class_method_handler, {"test": "value"}
        )
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["class_data"], "test_class")
        self.assertEqual(result["args"]["test"], "value")

        # Test classmethod with FlowManager (2+ parameters after cls)
        result = await self.call_function(
            flow_manager, TestHandlerClass.class_method_with_flow_manager, {"test": "value"}
        )
        self.assertEqual(result["status"], "success")
        self.assertTrue(result["has_flow_manager"])
        self.assertIs(result["flow_manager"], flow_manager)  # Verify it's the same instance
        self.assertEqual(result["class_data"], "test_class")
        self.assertEqual(result["args"]["test"], "value")

    async def test_transition_func_error_handling(self):
        """Test error handling in transition functions."""
        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )
        await flow_manager.initialize()

        async def error_handler(args, flow_manager):
            raise ValueError("Test error")

        # The function catches the error and reports it as its result
        result = await self.call_function(flow_manager, error_handler)
        self.assertEqual(result["status"], "error")
        self.assertIn("Test error", result["error"])

    async def test_transition_in_yaml_rejected_outside_a_configured_flow(self):
        """A node built in Python has nothing to decide a deferred transition."""
        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )
        await flow_manager.initialize()

        async def defers(args, flow_manager):
            return {"ok": True}, TRANSITION_IN_YAML

        result = await self.call_function(flow_manager, defers)
        self.assertEqual(result["status"], "error")
        self.assertIn("TRANSITION_IN_YAML", result["error"])
        self.assertIn("not built from a flow config", result["error"])

    async def test_node_validation_edge_cases(self):
        """Test edge cases in node validation."""
        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )
        await flow_manager.initialize()

        # Test invalid function format (dict instead of FlowsFunctionSchema)
        invalid_config = {
            "task_messages": [{"role": "developer", "content": "Test"}],
            "functions": [{"type": "function"}],
        }
        with self.assertRaises(FlowError) as context:
            await flow_manager.set_node_from_config(invalid_config)
        self.assertIn("Invalid function format", str(context.exception))

        # A FlowsFunctionSchema requires a handler: omitting it is a construction-time error.
        with self.assertRaises(TypeError):
            FlowsFunctionSchema(
                name="test_func",
                description="Test",
                properties={},
                required=[],
            )

    async def test_action_execution_error_handling(self):
        """Test error handling in action execution."""
        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )
        await flow_manager.initialize()

        # Create node config with actions that will fail
        node_config: NodeConfig = {
            "task_messages": [{"role": "developer", "content": "Test"}],
            "functions": [],
            "pre_actions": [{"type": "invalid_action"}],
            "post_actions": [{"type": "another_invalid_action"}],
        }

        # Should raise FlowError due to invalid actions
        with self.assertRaises(FlowError):
            await flow_manager.set_node_from_config(node_config)

        # Verify error handling for pre and post actions separately
        for key in ("pre_actions", "post_actions"):
            with self.subTest(key=key):
                with self.assertRaises(FlowError):
                    await flow_manager.set_node_from_config(
                        {"task_messages": [], key: [{"type": "invalid_action"}]}
                    )

    async def test_update_llm_context_error_handling(self):
        """Test error handling in LLM context updates."""
        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )
        await flow_manager.initialize()

        # Mock worker to raise error on queue_frames
        self.mock_worker.queue_frames.side_effect = Exception("Queue error")

        with self.assertRaises(FlowError) as context:
            await flow_manager.set_node_from_config(
                {"task_messages": [{"role": "developer", "content": "Test"}]}
            )
        self.assertIn("Context update failed: Queue error", str(context.exception))

    async def test_function_declarations_processing(self):
        """Test processing of function declarations format."""
        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )
        await flow_manager.initialize()

        async def test_handler(args):
            return {"status": "success"}

        # Create node config with multiple FlowsFunctionSchema functions
        node_config: NodeConfig = {
            "task_messages": [{"role": "developer", "content": "Test"}],
            "functions": [
                FlowsFunctionSchema(
                    name="test1",
                    description="Test function 1",
                    properties={},
                    required=[],
                    handler=test_handler,
                ),
                FlowsFunctionSchema(
                    name="test2",
                    description="Test function 2",
                    properties={},
                    required=[],
                    handler=test_handler,
                ),
            ],
        }

        # Set node and verify function registration
        await flow_manager.set_node_from_config(node_config)

        # Verify both functions were advertised
        self.assertEqual(set(get_advertised_tool_handlers(self.mock_worker)), {"test1", "test2"})

    async def test_role_message_inheritance(self):
        """Test that role_message is sent as LLMUpdateSettingsFrame."""
        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )
        await flow_manager.initialize()

        # First node with role_message (singular)
        first_node: NodeConfig = {
            "role_message": "You are a helpful assistant.",
            "task_messages": [{"role": "developer", "content": "First task."}],
            "functions": [],
        }

        # Second node without role messages
        second_node: NodeConfig = {
            "task_messages": [{"role": "developer", "content": "Second task."}],
            "functions": [],
        }

        # Set first node
        await flow_manager.set_node_from_config(first_node)
        first_call = self.mock_worker.queue_frames.call_args_list[0]
        first_frames = first_call[0][0]

        # Verify LLMUpdateSettingsFrame with system_instruction
        settings_frames = [f for f in first_frames if isinstance(f, LLMUpdateSettingsFrame)]
        self.assertEqual(len(settings_frames), 1)
        self.assertEqual(
            settings_frames[0].delta.system_instruction, "You are a helpful assistant."
        )

        # Verify AppendFrame contains only task_messages (not role_messages)
        append_frames = [f for f in first_frames if isinstance(f, LLMMessagesAppendFrame)]
        self.assertEqual(len(append_frames), 1)
        self.assertEqual(append_frames[0].messages, first_node["task_messages"])

        # Verify frame ordering: LLMUpdateSettingsFrame before LLMMessagesAppendFrame
        settings_idx = first_frames.index(settings_frames[0])
        append_idx = first_frames.index(append_frames[0])
        self.assertLess(settings_idx, append_idx)

        # Reset mock and set second node
        self.mock_worker.queue_frames.reset_mock()
        await flow_manager.set_node_from_config(second_node)

        # Verify no LLMUpdateSettingsFrame for second node (no role_messages)
        second_call = self.mock_worker.queue_frames.call_args_list[0]
        second_frames = second_call[0][0]
        settings_frames = [f for f in second_frames if isinstance(f, LLMUpdateSettingsFrame)]
        self.assertEqual(len(settings_frames), 0)

        # Verify AppendFrame with only task messages
        append_frames = [f for f in second_frames if isinstance(f, LLMMessagesAppendFrame)]
        self.assertEqual(len(append_frames), 1)
        self.assertEqual(append_frames[0].messages, second_node["task_messages"])

    async def test_frame_type_selection(self):
        """Test that the context-update frame type follows the context strategy.

        Under the default (APPEND) strategy, the context update appends for
        every node.
        """
        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )
        await flow_manager.initialize()

        test_node: NodeConfig = {
            "task_messages": [{"role": "developer", "content": "Test task."}],
            "functions": [],
        }

        # Under the default strategy the first node appends.
        await flow_manager.set_node_from_config(test_node)
        first_call = self.mock_worker.queue_frames.call_args_list[0]  # Get first call
        first_frames = first_call[0][0]
        self.assertTrue(
            any(isinstance(f, LLMMessagesAppendFrame) for f in first_frames),
            "First node should use AppendFrame under the default strategy",
        )
        self.assertFalse(
            any(isinstance(f, LLMMessagesUpdateFrame) for f in first_frames),
            "First node should not use UpdateFrame under the default strategy",
        )

        # Reset mock
        self.mock_worker.queue_frames.reset_mock()

        # Subsequent node should also use AppendFrame
        await flow_manager.set_node_from_config(test_node)
        first_call = self.mock_worker.queue_frames.call_args_list[0]  # Get first call
        second_frames = first_call[0][0]
        self.assertTrue(
            any(isinstance(f, LLMMessagesAppendFrame) for f in second_frames),
            "Subsequent nodes should use AppendFrame",
        )
        self.assertFalse(
            any(isinstance(f, LLMMessagesUpdateFrame) for f in second_frames),
            "Subsequent nodes should not use UpdateFrame",
        )

    async def test_edge_vs_node_function_behavior(self):
        """Test different completion behavior for edge and node functions."""
        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )
        await flow_manager.initialize()

        # Create test functions
        async def test_handler(args):
            return {"status": "success"}

        async def consolidated_test_handler_1(args):
            next_node = {
                "task_messages": [{"role": "developer", "content": "Next"}],
                "functions": [],
            }
            return {"status": "success"}, next_node

        async def consolidated_test_handler_2(args):
            next_node = {
                "task_messages": [{"role": "developer", "content": "Next"}],
                "functions": [],
            }
            return {"status": "success"}, next_node

        # Create node with both types of functions
        node_config: NodeConfig = {
            "name": "test",
            "task_messages": [{"role": "developer", "content": "Test"}],
            "functions": [
                FlowsFunctionSchema(
                    name="node_function",
                    description="Node function",
                    properties={},
                    required=[],
                    handler=test_handler,
                ),
                FlowsFunctionSchema(
                    name="edge_function_1",
                    description="Edge function",
                    properties={},
                    required=[],
                    handler=consolidated_test_handler_1,
                ),
                FlowsFunctionSchema(
                    name="edge_function_2",
                    description="Edge function",
                    properties={},
                    required=[],
                    handler=consolidated_test_handler_2,
                ),
            ],
        }

        await flow_manager.set_node_from_config(node_config)

        # Get the advertised handlers (which the LLM service auto-registers)
        handlers = get_advertised_tool_handlers(self.mock_worker)
        node_func = handlers["node_function"]
        edge_func_1 = handlers["edge_function_1"]
        edge_func_2 = handlers["edge_function_2"]

        # Test node function
        self.mock_worker.queue_frames.reset_mock()
        node_result = None
        node_properties = None

        async def node_callback(result, *, properties=None):
            nonlocal node_result, node_properties
            node_result = result
            node_properties = properties

        params_1 = FunctionCallParams(
            function_name="node_function",
            tool_call_id="id1",
            arguments={},
            llm=None,
            pipeline_worker=self.mock_worker,
            context=None,
            result_callback=node_callback,
        )

        await node_func(params_1)
        # Node function should not set run_llm=False
        self.assertTrue(node_properties is None or node_properties.run_llm is not False)

        # Test edge function 1
        self.mock_worker.queue_frames.reset_mock()
        edge_result_1 = None
        edge_properties_1 = None

        async def edge_callback_1(result, *, properties=None):
            nonlocal edge_result_1, edge_properties_1
            edge_result_1 = result
            edge_properties_1 = properties

        params_1 = FunctionCallParams(
            function_name="edge_function_1",
            tool_call_id="id2",
            arguments={},
            llm=None,
            pipeline_worker=self.mock_worker,
            context=None,
            result_callback=edge_callback_1,
        )

        await edge_func_1(params_1)
        # Edge functions should set run_llm=False
        self.assertTrue(edge_properties_1 is not None and edge_properties_1.run_llm is False)

        # Test edge function 2
        self.mock_worker.queue_frames.reset_mock()
        edge_result_2 = None
        edge_properties_2 = None

        async def edge_callback_2(result, *, properties=None):
            nonlocal edge_result_2, edge_properties_2
            edge_result_2 = result
            edge_properties_2 = properties

        params_2 = FunctionCallParams(
            function_name="edge_function_2",
            tool_call_id="id3",
            arguments={},
            llm=None,
            pipeline_worker=self.mock_worker,
            context=None,
            result_callback=edge_callback_2,
        )

        await edge_func_2(params_2)
        # Edge functions should set run_llm=False
        self.assertTrue(edge_properties_2 is not None and edge_properties_2.run_llm is False)

    async def test_no_response_function_behavior(self):
        """A function returning NO_RESPONSE finishes without responding or transitioning."""
        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )
        await flow_manager.initialize()

        async def handoff_handler(args):
            return {"status": "transferred"}, NO_RESPONSE

        node_config: NodeConfig = {
            "name": "test",
            "task_messages": [{"role": "developer", "content": "Test"}],
            "functions": [
                FlowsFunctionSchema(
                    name="handoff_function",
                    description="Hands off without responding",
                    properties={},
                    required=[],
                    handler=handoff_handler,
                ),
            ],
        }
        await flow_manager.set_node_from_config(node_config)
        handoff_func = get_advertised_tool_handlers(self.mock_worker)["handoff_function"]

        # Nothing should be queued (no context update, no completion) after the
        # node is set up.
        self.mock_worker.queue_frames.reset_mock()
        result = None
        properties = None

        async def callback(res, *, properties=None):
            nonlocal result
            result = res
            self._captured_properties = properties

        self._captured_properties = None
        params = FunctionCallParams(
            function_name="handoff_function",
            tool_call_id="id1",
            arguments={},
            llm=None,
            pipeline_worker=self.mock_worker,
            context=None,
            result_callback=callback,
        )
        await handoff_func(params)
        properties = self._captured_properties

        # The result is delivered, but with no completion and no transition.
        self.assertEqual(result, {"status": "transferred"})
        self.assertIsNotNone(properties)
        self.assertFalse(properties.run_llm)
        self.assertIsNone(properties.on_context_updated)
        # Unlike an edge function, NO_RESPONSE writes nothing to the (possibly
        # shared) context.
        self.mock_worker.queue_frames.assert_not_called()

    @patch("pipecat.flows.manager.LLMRunFrame")
    async def test_completion_timing(self, mock_llm_run_frame):
        """Test that completions occur at the right time."""
        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )
        await flow_manager.initialize()

        # Test initial node setup
        self.mock_worker.queue_frames.reset_mock()
        mock_llm_run_frame.reset_mock()

        await flow_manager.set_node_from_config(
            {
                "task_messages": [{"role": "developer", "content": "Test"}],
                "functions": [],
            },
        )

        # Should see context update and completion trigger
        # First call is for updating context
        self.assertTrue(self.mock_worker.queue_frames.called)

        # Verify that LLM completion was triggered by checking LLMRunFrame instantiation
        mock_llm_run_frame.assert_called_once()

        # Test node transition by directly setting next node
        next_node: NodeConfig = {
            "task_messages": [{"role": "developer", "content": "Next test"}],
            "functions": [],
        }

        self.mock_worker.queue_frames.reset_mock()
        mock_llm_run_frame.reset_mock()

        await flow_manager.set_node_from_config(next_node)

        # Should see context update and completion trigger again
        self.assertTrue(self.mock_worker.queue_frames.called)
        mock_llm_run_frame.assert_called_once()

    async def test_get_current_context(self):
        """Test getting current conversation context."""
        messages = [{"role": "developer", "content": "Test message"}]
        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=LLMContextAggregatorPair(LLMContext(messages)),
        )
        await flow_manager.initialize()

        # Test getting context
        context = flow_manager.get_current_context()
        self.assertEqual(context, messages)

        # Test error when context aggregator is not available
        flow_manager = FlowManager(
            worker=self.mock_worker, llm=self.mock_llm, context_aggregator=None
        )
        with self.assertRaises(FlowError) as context:
            flow_manager.get_current_context()
        self.assertIn("No context aggregator available", str(context.exception))

    async def test_handler_with_flow_manager(self):
        """Test function handler that receives both args and flow_manager."""
        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )
        await flow_manager.initialize()

        handler_called = False
        correct_flow_manager = False

        async def modern_handler(args: FlowArgs, flow_mgr: FlowManager) -> FlowResult:
            nonlocal handler_called, correct_flow_manager
            handler_called = True
            correct_flow_manager = flow_mgr is flow_manager
            return {"status": "success", "args_received": args, "has_flow_manager": True}

        result = await self.call_function(flow_manager, modern_handler, {"test": "value"})

        self.assertTrue(handler_called)
        self.assertTrue(correct_flow_manager)
        self.assertEqual(result["args_received"]["test"], "value")
        self.assertTrue(result["has_flow_manager"])

    async def test_node_without_functions(self):
        """Test node configuration without functions field."""
        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )
        await flow_manager.initialize()

        # Create node config without functions field
        node_config: NodeConfig = {
            "task_messages": [{"role": "developer", "content": "Test task without functions."}],
        }

        # Set node and verify it works without error
        await flow_manager.set_node_from_config(node_config)

        # Verify no functions are advertised
        self.assertEqual(get_advertised_tool_handlers(self.mock_worker), {})

        # Verify LLM tools were still set (with empty or placeholder functions)
        tools_frames_call = [
            call
            for call in self.mock_worker.queue_frames.call_args_list
            if any(isinstance(frame, LLMSetToolsFrame) for frame in call[0][0])
        ]
        self.assertTrue(len(tools_frames_call) > 0, "Should have called LLMSetToolsFrame")

    async def test_node_with_empty_functions(self):
        """Test node configuration with empty functions list."""
        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )
        await flow_manager.initialize()

        # Create node config with empty functions list
        node_config: NodeConfig = {
            "task_messages": [{"role": "developer", "content": "Test task with empty functions."}],
            "functions": [],
        }

        # Set node and verify it works without error
        await flow_manager.set_node_from_config(node_config)

        # Verify no functions are advertised
        self.assertEqual(get_advertised_tool_handlers(self.mock_worker), {})

        # Verify LLM tools were still set (with empty or placeholder functions)
        tools_frames_call = [
            call
            for call in self.mock_worker.queue_frames.call_args_list
            if any(isinstance(frame, LLMSetToolsFrame) for frame in call[0][0])
        ]
        self.assertTrue(len(tools_frames_call) > 0, "Should have called LLMSetToolsFrame")

    async def test_role_message_singular(self):
        """Test that plain string role_message (singular) works correctly."""
        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )
        await flow_manager.initialize()

        node: NodeConfig = {
            "role_message": "You are a helpful assistant.",
            "task_messages": [{"role": "developer", "content": "Do the task."}],
            "functions": [],
        }

        await flow_manager.set_node_from_config(node)
        first_call = self.mock_worker.queue_frames.call_args_list[0]
        first_frames = first_call[0][0]

        # Verify LLMUpdateSettingsFrame with correct system_instruction
        settings_frames = [f for f in first_frames if isinstance(f, LLMUpdateSettingsFrame)]
        self.assertEqual(len(settings_frames), 1)
        self.assertEqual(
            settings_frames[0].delta.system_instruction, "You are a helpful assistant."
        )

        # Verify messages frame contains only task_messages
        append_frames = [f for f in first_frames if isinstance(f, LLMMessagesAppendFrame)]
        self.assertEqual(len(append_frames), 1)
        self.assertEqual(append_frames[0].messages, node["task_messages"])

    async def test_role_messages_persist_across_reset(self):
        """Test that system instruction persists when a RESET node omits role_message."""
        from pipecat.flows.types import ContextStrategy, ContextStrategyConfig

        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
            context_strategy=ContextStrategyConfig(strategy=ContextStrategy.RESET),
        )
        await flow_manager.initialize()

        # First node sets role_message
        first_node: NodeConfig = {
            "role_message": "You are a helpful assistant.",
            "task_messages": [{"role": "developer", "content": "First task."}],
            "functions": [],
        }

        await flow_manager.set_node_from_config(first_node)
        first_call = self.mock_worker.queue_frames.call_args_list[0]
        first_frames = first_call[0][0]

        # Verify first node sends LLMUpdateSettingsFrame
        settings_frames = [f for f in first_frames if isinstance(f, LLMUpdateSettingsFrame)]
        self.assertEqual(len(settings_frames), 1)
        self.assertEqual(
            settings_frames[0].delta.system_instruction, "You are a helpful assistant."
        )

        # Second node with RESET strategy but no role_messages
        self.mock_worker.queue_frames.reset_mock()
        second_node: NodeConfig = {
            "task_messages": [{"role": "developer", "content": "Second task."}],
            "functions": [],
        }

        await flow_manager.set_node_from_config(second_node)
        second_call = self.mock_worker.queue_frames.call_args_list[0]
        second_frames = second_call[0][0]

        # No LLMUpdateSettingsFrame since no role_message — system instruction
        # persists in LLM settings from the first node
        settings_frames = [f for f in second_frames if isinstance(f, LLMUpdateSettingsFrame)]
        self.assertEqual(len(settings_frames), 0)

        # Verify RESET still uses UpdateFrame for context messages
        update_frames = [f for f in second_frames if isinstance(f, LLMMessagesUpdateFrame)]
        self.assertEqual(len(update_frames), 1)
        self.assertEqual(update_frames[0].messages, second_node["task_messages"])

    async def test_role_messages_deprecated_warning(self):
        """Test that using role_messages (plural) emits a DeprecationWarning."""
        import warnings

        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )
        await flow_manager.initialize()

        node: NodeConfig = {
            "role_messages": [{"role": "developer", "content": "You are a helpful assistant."}],
            "task_messages": [{"role": "developer", "content": "Do the task."}],
            "functions": [],
        }

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            await flow_manager.set_node_from_config(node)

            deprecation_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
            self.assertEqual(len(deprecation_warnings), 1)
            self.assertIn("role_messages", str(deprecation_warnings[0].message))
            self.assertIn("role_message", str(deprecation_warnings[0].message))

        # Verify the node still works correctly despite the warning —
        # legacy role_messages go into context messages, not LLMUpdateSettingsFrame
        first_call = self.mock_worker.queue_frames.call_args_list[0]
        first_frames = first_call[0][0]
        settings_frames = [f for f in first_frames if isinstance(f, LLMUpdateSettingsFrame)]
        self.assertEqual(len(settings_frames), 0)

        append_frames = [f for f in first_frames if isinstance(f, LLMMessagesAppendFrame)]
        self.assertEqual(len(append_frames), 1)
        self.assertEqual(
            append_frames[0].messages[0],
            {"role": "developer", "content": "You are a helpful assistant."},
        )

        # Verify the warning is only emitted once
        self.mock_worker.queue_frames.reset_mock()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            await flow_manager.set_node_from_config(node)
            deprecation_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
            self.assertEqual(len(deprecation_warnings), 0)

    async def test_role_message_and_role_messages_both_specified(self):
        """Test that role_message takes precedence when both are specified."""
        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )
        await flow_manager.initialize()

        node: NodeConfig = {
            "role_message": "I am the preferred role.",
            "role_messages": [{"role": "developer", "content": "I am the deprecated role."}],
            "task_messages": [{"role": "developer", "content": "Do the task."}],
            "functions": [],
        }

        with patch("pipecat.flows.manager.logger") as mock_logger:
            await flow_manager.set_node_from_config(node)
            mock_logger.warning.assert_any_call(
                "Both 'role_message' and 'role_messages' specified; using 'role_message'"
            )

        first_call = self.mock_worker.queue_frames.call_args_list[0]
        first_frames = first_call[0][0]
        settings_frames = [f for f in first_frames if isinstance(f, LLMUpdateSettingsFrame)]
        self.assertEqual(len(settings_frames), 1)
        self.assertEqual(settings_frames[0].delta.system_instruction, "I am the preferred role.")

    async def test_role_messages_list_format_still_works(self):
        """Test that legacy list-of-dicts role_messages are prepended to context messages."""
        import warnings

        flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=self.mock_llm,
            context_aggregator=self.mock_context_aggregator,
        )
        await flow_manager.initialize()

        node: NodeConfig = {
            "role_messages": [
                {"role": "developer", "content": "You are a helpful assistant."},
                {"role": "developer", "content": "Be concise."},
            ],
            "task_messages": [{"role": "developer", "content": "Do the task."}],
            "functions": [],
        }

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            await flow_manager.set_node_from_config(node)
            # Should emit deprecation warning for role_messages
            deprecation_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
            self.assertEqual(len(deprecation_warnings), 1)

        first_call = self.mock_worker.queue_frames.call_args_list[0]
        first_frames = first_call[0][0]

        # Legacy role_messages should NOT produce LLMUpdateSettingsFrame
        settings_frames = [f for f in first_frames if isinstance(f, LLMUpdateSettingsFrame)]
        self.assertEqual(len(settings_frames), 0)

        # Legacy role_messages should be prepended to context messages
        append_frames = [f for f in first_frames if isinstance(f, LLMMessagesAppendFrame)]
        self.assertEqual(len(append_frames), 1)
        messages = append_frames[0].messages
        self.assertEqual(
            messages[0], {"role": "developer", "content": "You are a helpful assistant."}
        )
        self.assertEqual(messages[1], {"role": "developer", "content": "Be concise."})
        self.assertEqual(messages[2], {"role": "developer", "content": "Do the task."})


class TestNodeEnteredEvent(unittest.IsolatedAsyncioTestCase):
    """The ``on_node_entered`` event."""

    async def asyncSetUp(self):
        self.mock_worker = make_mock_worker()
        self.llm = OpenAILLMService(api_key="test-key")
        assistant = MagicMock()
        type(assistant).has_function_calls_in_progress = PropertyMock(return_value=False)
        self.context_aggregator = MagicMock()
        self.context_aggregator.user = MagicMock(return_value=MagicMock())
        self.context_aggregator.assistant = MagicMock(return_value=assistant)

    def make_manager(self, worker=None, **kwargs) -> tuple[FlowManager, list[NodeEntered]]:
        """A manager, and the list its ``on_node_entered`` handler appends to."""
        flow_manager = FlowManager(
            worker=worker or self.mock_worker,
            llm=self.llm,
            context_aggregator=self.context_aggregator,
            **kwargs,
        )
        entered: list[NodeEntered] = []

        @flow_manager.event_handler("on_node_entered")
        async def on_node_entered(flow_manager, event):
            entered.append(event)

        return flow_manager, entered

    @staticmethod
    def node(name: str, *functions: FlowsFunctionSchema, **extras) -> NodeConfig:
        return {
            "name": name,
            "task_messages": [{"role": "developer", "content": name}],
            "functions": list(functions),
            **extras,
        }

    @staticmethod
    def edge(name: str, next_node: NodeConfig, **kwargs) -> FlowsFunctionSchema:
        """A function that moves the flow to ``next_node``."""

        async def handler(args, flow_manager):
            return None, next_node

        return FlowsFunctionSchema(
            name=name, description=name, properties={}, required=[], handler=handler, **kwargs
        )

    async def invoke(self, name: str, worker=None):
        """Call an advertised tool the way the LLM service would, then let the
        context-updated callback fire so a pending transition executes."""
        handler = get_advertised_tool_handlers(worker or self.mock_worker)[name]

        async def result_callback(result, *, properties=None):
            if properties is not None and properties.on_context_updated is not None:
                await properties.on_context_updated()

        await handler(
            FunctionCallParams(
                function_name=name,
                tool_call_id="t1",
                arguments={},
                llm=self.llm,
                pipeline_worker=worker or self.mock_worker,
                context=None,
                result_callback=result_callback,
            )
        )

    @staticmethod
    def queued_frame_types(worker) -> list[str]:
        return [
            type(frame).__name__
            for call in worker.queue_frames.call_args_list
            for frame in call.args[0]
        ]

    @staticmethod
    def rtvi_messages(worker) -> list[dict]:
        """The data of every flow-node-entered message queued on the worker, as sent."""
        return [
            call.args[0].data.model_dump(exclude_none=True)
            for call in worker.queue_frame.call_args_list
            if isinstance(call.args[0], RTVIFlowNodeEnteredFrame)
        ]

    async def test_rtvi_client_is_told_about_each_node(self):
        booking = self.node("booking", metadata={"step": 2})
        start = self.node("start", self.edge("begin", booking, metadata={"exit": "begun"}))
        flow_manager = FlowManager(
            worker=self.mock_worker, llm=self.llm, context_aggregator=self.context_aggregator
        )

        await flow_manager.initialize(start)
        self.assertEqual(
            self.rtvi_messages(self.mock_worker),
            [{"node": "start"}],
        )

        await self.invoke("begin")
        self.assertEqual(
            self.rtvi_messages(self.mock_worker)[1],
            {
                "node": "booking",
                "previous_node": "start",
                "function": "begin",
                "metadata": {"step": 2},
                "function_metadata": {"exit": "begun"},
            },
        )

    async def test_parent_of_a_subflow_node(self):
        flow_manager, entered = self.make_manager()
        await flow_manager.initialize(self.node("start"))
        await flow_manager.set_node_from_config(self.node("verify.ask", parent="verify"))

        self.assertIsNone(entered[0].parent)
        self.assertEqual(entered[1].parent, "verify")
        self.assertEqual(
            self.rtvi_messages(self.mock_worker),
            [
                {"node": "start"},
                {
                    "node": "verify.ask",
                    "previous_node": "start",
                    "parent": "verify",
                },
            ],
        )

    async def test_metadata_that_is_not_json_is_left_out_of_the_rtvi_message(self):
        lock = threading.Lock()
        booking = self.node("booking", metadata={"lock": lock})
        start = self.node("start", self.edge("begin", booking, metadata={"handle": object()}))
        flow_manager, entered = self.make_manager()

        with patch("pipecat.flows.manager.logger") as mock_logger:
            await flow_manager.initialize(start)
            await self.invoke("begin")

        # The node is entered, and handlers get the metadata as the application wrote it.
        self.assertEqual(flow_manager.current_node, "booking")
        self.assertEqual(self.queued_frame_types(self.mock_worker)[-1], "LLMRunFrame")
        self.assertIs(entered[1].metadata["lock"], lock)
        self.assertEqual(
            self.rtvi_messages(self.mock_worker)[1],
            {"node": "booking", "previous_node": "start", "function": "begin"},
        )
        self.assertEqual(mock_logger.warning.call_count, 2)

    async def test_metadata_keys_reach_the_client_as_json_strings(self):
        flow_manager, entered = self.make_manager()
        await flow_manager.initialize(self.node("start", metadata={1: "one"}))

        self.assertEqual(entered[0].metadata, {1: "one"})
        self.assertEqual(
            self.rtvi_messages(self.mock_worker), [{"node": "start", "metadata": {"1": "one"}}]
        )

    async def test_rtvi_message_follows_the_handlers_and_precedes_the_llm_run(self):
        calls = MagicMock()
        self.mock_worker.queue_frame.side_effect = lambda frame: calls.frame(type(frame).__name__)
        self.mock_worker.queue_frames.side_effect = lambda frames: [
            calls.frame(type(frame).__name__) for frame in frames
        ]
        flow_manager = FlowManager(
            worker=self.mock_worker, llm=self.llm, context_aggregator=self.context_aggregator
        )

        @flow_manager.event_handler("on_node_entered")
        async def on_node_entered(flow_manager, event):
            calls.handler()

        await flow_manager.initialize(self.node("start"))

        order = [c[0] if c[0] == "handler" else c.args[0] for c in calls.mock_calls]
        self.assertEqual(order[-3:], ["handler", "RTVIFlowNodeEnteredFrame", "LLMRunFrame"])

    async def test_initialize_enters_the_first_node(self):
        flow_manager, entered = self.make_manager()
        await flow_manager.initialize(self.node("start"))

        self.assertEqual(entered, [NodeEntered(node="start")])
        self.assertIsNone(entered[0].previous_node)
        self.assertIsNone(entered[0].function)

    async def test_initialize_without_a_node_enters_nothing(self):
        flow_manager, entered = self.make_manager()
        await flow_manager.initialize()
        self.assertEqual(entered, [])

    async def test_edge_function_transition(self):
        booking = self.node("booking", metadata={"step": 2})
        start = self.node(
            "start",
            self.edge("begin", booking, metadata={"exit": "begun"}),
            self.edge("skip", booking),
        )
        flow_manager, entered = self.make_manager()
        await flow_manager.initialize(start)

        await self.invoke("begin")

        self.assertEqual(
            entered[1],
            NodeEntered(
                node="booking",
                previous_node="start",
                function="begin",
                metadata={"step": 2},
                function_metadata={"exit": "begun"},
            ),
        )

    async def test_function_without_metadata(self):
        start = self.node("start", self.edge("skip", self.node("booking")))
        flow_manager, entered = self.make_manager()
        await flow_manager.initialize(start)

        await self.invoke("skip")

        self.assertEqual(
            entered[1], NodeEntered(node="booking", previous_node="start", function="skip")
        )

    async def test_global_function_transition(self):
        help_desk = self.node("help_desk")
        flow_manager, entered = self.make_manager(
            global_functions=[self.edge("get_help", help_desk, metadata={"exit": "help"})]
        )
        await flow_manager.initialize(self.node("start"))

        await self.invoke("get_help")

        self.assertEqual(entered[1].function, "get_help")
        self.assertEqual(entered[1].function_metadata, {"exit": "help"})

    async def test_function_metadata_comes_from_the_node_being_left(self):
        end = self.node("end")
        middle = self.node("middle", self.edge("go", end, metadata={"from": "middle"}))
        start = self.node("start", self.edge("go", middle, metadata={"from": "start"}))
        flow_manager, entered = self.make_manager()
        await flow_manager.initialize(start)

        await self.invoke("go")
        await self.invoke("go")

        self.assertEqual([e.node for e in entered], ["start", "middle", "end"])
        self.assertEqual(entered[1].function_metadata, {"from": "start"})
        self.assertEqual(entered[2].function_metadata, {"from": "middle"})

    async def test_set_node_from_config(self):
        flow_manager, entered = self.make_manager()
        await flow_manager.initialize(self.node("start", metadata={"step": 1}))
        await flow_manager.set_node_from_config(self.node("other"))

        self.assertEqual(entered[0].metadata, {"step": 1})
        self.assertEqual(entered[1], NodeEntered(node="other", previous_node="start"))

    async def test_reentering_a_node_fires_again(self):
        flow_manager, entered = self.make_manager()
        await flow_manager.initialize(self.node("start"))
        await flow_manager.set_node_from_config(self.node("start"))

        self.assertEqual(
            entered, [NodeEntered(node="start"), NodeEntered(node="start", previous_node="start")]
        )

    async def test_handler_runs_after_the_node_is_set_and_before_the_llm_runs(self):
        flow_manager = FlowManager(
            worker=self.mock_worker, llm=self.llm, context_aggregator=self.context_aggregator
        )
        seen = []

        @flow_manager.event_handler("on_node_entered")
        async def on_node_entered(flow_manager, event):
            seen.append((flow_manager.current_node, self.queued_frame_types(self.mock_worker)))

        await flow_manager.initialize(self.node("start"))

        ((current_node, frames_before),) = seen
        self.assertEqual(current_node, "start")
        self.assertIn("LLMSetToolsFrame", frames_before)
        self.assertNotIn("LLMRunFrame", frames_before)
        self.assertEqual(self.queued_frame_types(self.mock_worker)[-1], "LLMRunFrame")

    async def test_sync_handler(self):
        flow_manager = FlowManager(
            worker=self.mock_worker, llm=self.llm, context_aggregator=self.context_aggregator
        )
        entered = []
        flow_manager.add_event_handler("on_node_entered", lambda fm, event: entered.append(event))

        await flow_manager.initialize(self.node("start"))

        self.assertEqual(entered, [NodeEntered(node="start")])

    async def test_failing_handler_does_not_stop_the_transition(self):
        flow_manager = FlowManager(
            worker=self.mock_worker, llm=self.llm, context_aggregator=self.context_aggregator
        )
        later = []

        @flow_manager.event_handler("on_node_entered")
        async def failing(flow_manager, event):
            raise RuntimeError("handler failed")

        @flow_manager.event_handler("on_node_entered")
        async def after(flow_manager, event):
            later.append(event.node)

        await flow_manager.initialize(self.node("start", self.edge("go", self.node("next"))))
        await self.invoke("go")

        self.assertEqual(flow_manager.current_node, "next")
        self.assertEqual(later, ["start", "next"])
        self.assertEqual(self.queued_frame_types(self.mock_worker).count("LLMRunFrame"), 2)

    async def test_frames_are_the_same_with_and_without_a_handler(self):
        def flow() -> NodeConfig:
            return self.node("start", self.edge("go", self.node("next", metadata={"step": 2})))

        with_handler = make_mock_worker()
        flow_manager, entered = self.make_manager(worker=with_handler)
        await flow_manager.initialize(flow())
        await self.invoke("go", worker=with_handler)

        without_handler = make_mock_worker()
        flow_manager = FlowManager(
            worker=without_handler, llm=self.llm, context_aggregator=self.context_aggregator
        )
        await flow_manager.initialize(flow())
        await self.invoke("go", worker=without_handler)

        self.assertEqual(len(entered), 2)
        self.assertEqual(flow_manager.current_node, "next")
        self.assertEqual(
            self.queued_frame_types(with_handler), self.queued_frame_types(without_handler)
        )
        self.assertEqual(
            with_handler.queue_frame.call_count, without_handler.queue_frame.call_count
        )


class TestDeferredPostActions(unittest.IsolatedAsyncioTestCase):
    """Post-actions a node defers until the bot finishes its first reply."""

    async def asyncSetUp(self):
        self.mock_worker = make_mock_worker()
        assistant = MagicMock()
        type(assistant).has_function_calls_in_progress = PropertyMock(return_value=False)
        context_aggregator = MagicMock()
        context_aggregator.assistant = MagicMock(return_value=assistant)
        self.flow_manager = FlowManager(
            worker=self.mock_worker,
            llm=OpenAILLMService(api_key="test-key"),
            context_aggregator=context_aggregator,
        )
        self.ran: list[str] = []

        async def record(action, flow_manager):
            self.ran.append(action["name"])

        await self.flow_manager.initialize(
            {
                "name": "a",
                "task_messages": [{"role": "developer", "content": "a"}],
                "post_actions": [{"type": "function", "handler": record, "name": "a_post"}],
                "respond_immediately": False,
            }
        )

    async def bot_stops_speaking(self):
        await self.mock_worker.on_frame_reached_downstream(
            self.mock_worker, BotStoppedSpeakingFrame()
        )

    async def test_failed_transition_keeps_the_previous_nodes_post_actions(self):
        async def fail(action, flow_manager):
            raise RuntimeError("pre-action failed")

        broken: NodeConfig = {
            "name": "b",
            "task_messages": [{"role": "developer", "content": "b"}],
            "pre_actions": [{"type": "fail", "handler": fail}],
        }
        with self.assertRaises(FlowError):
            await self.flow_manager.set_node_from_config(broken)

        self.assertEqual(self.flow_manager.current_node, "a")
        await self.bot_stops_speaking()
        self.assertEqual(self.ran, ["a_post"])

    async def test_entered_node_drops_the_previous_nodes_post_actions(self):
        await self.flow_manager.set_node_from_config(
            {"name": "b", "task_messages": [{"role": "developer", "content": "b"}]}
        )

        await self.bot_stops_speaking()
        self.assertEqual(self.ran, [])


class TestDuplicateFunctionNames(unittest.IsolatedAsyncioTestCase):
    """Function names must be unique across a node's functions and global functions."""

    async def asyncSetUp(self):
        self.mock_worker = make_mock_worker()
        self.llm = OpenAILLMService(api_key="test-key")
        assistant = MagicMock()
        type(assistant).has_function_calls_in_progress = PropertyMock(return_value=False)
        self.context_aggregator = MagicMock()
        self.context_aggregator.user = MagicMock(return_value=MagicMock())
        self.context_aggregator.assistant = MagicMock(return_value=assistant)

    def make_manager(self, global_functions=None) -> FlowManager:
        return FlowManager(
            worker=self.mock_worker,
            llm=self.llm,
            context_aggregator=self.context_aggregator,
            global_functions=global_functions,
        )

    @staticmethod
    def schema(name: str) -> FlowsFunctionSchema:
        async def handler(args, flow_manager):
            return None, None

        return FlowsFunctionSchema(
            name=name, description=name, properties={}, required=[], handler=handler
        )

    @staticmethod
    def node(name: str, *functions) -> NodeConfig:
        return {
            "name": name,
            "task_messages": [{"role": "developer", "content": name}],
            "functions": list(functions),
        }

    async def test_duplicate_schema_names_in_node_fail_initialize(self):
        flow_manager = self.make_manager()

        with self.assertRaises(FlowInitializationError) as context:
            await flow_manager.initialize(self.node("n", self.schema("dup"), self.schema("dup")))

        self.assertIn("Duplicate function 'dup'", str(context.exception))
        self.assertEqual(get_advertised_tool_handlers(self.mock_worker), {})

    async def test_direct_function_colliding_with_schema_fails_initialize(self):
        flow_manager = self.make_manager()

        async def lookup(flow_manager, city: str):
            """Look up a city.

            Args:
                city: A city.
            """
            return None, None

        with self.assertRaises(FlowInitializationError) as context:
            await flow_manager.initialize(self.node("n", self.schema("lookup"), lookup))

        self.assertIn("Duplicate function 'lookup'", str(context.exception))
        self.assertEqual(get_advertised_tool_handlers(self.mock_worker), {})

    async def test_node_function_shadowing_global_fails_initialize(self):
        flow_manager = self.make_manager(global_functions=[self.schema("help")])

        with self.assertRaises(FlowInitializationError) as context:
            await flow_manager.initialize(self.node("n", self.schema("help")))

        self.assertIn("Duplicate function 'help'", str(context.exception))
        self.assertEqual(get_advertised_tool_handlers(self.mock_worker), {})

    async def test_duplicate_global_functions_fail_initialize(self):
        flow_manager = self.make_manager(
            global_functions=[self.schema("help"), self.schema("help")]
        )

        with self.assertRaises(FlowInitializationError) as context:
            await flow_manager.initialize(self.node("n"))

        self.assertIn("Duplicate function 'help'", str(context.exception))
        self.assertEqual(get_advertised_tool_handlers(self.mock_worker), {})

    async def test_transition_to_duplicate_node_keeps_current_state(self):
        flow_manager = self.make_manager()
        await flow_manager.initialize(self.node("a", self.schema("a_fn")))
        self.mock_worker.queue_frames.reset_mock()

        with self.assertRaises(FlowError):
            await flow_manager.set_node_from_config(
                self.node("b", self.schema("dup"), self.schema("dup"))
            )

        self.assertEqual(flow_manager.current_node, "a")
        self.assertEqual(flow_manager._current_functions, {"a_fn"})
        self.assertEqual(get_advertised_tool_handlers(self.mock_worker), {})

    async def test_distinct_names_across_globals_and_node_succeed(self):
        async def lookup(flow_manager, city: str):
            """Look up a city.

            Args:
                city: A city.
            """
            return None, None

        flow_manager = self.make_manager(global_functions=[self.schema("help"), lookup])
        await flow_manager.initialize(self.node("n", self.schema("book")))

        self.assertEqual(flow_manager._current_functions, {"help", "lookup", "book"})
        self.assertEqual(
            {tool.name for tool in get_advertised_tools(self.mock_worker).standard_tools},
            {"help", "lookup", "book"},
        )

    async def test_duplicate_function_names_do_not_run_pre_actions(self):
        flow_manager = self.make_manager()
        pre_action_handler = AsyncMock()
        node: NodeConfig = {
            "name": "bad",
            "task_messages": [{"role": "developer", "content": "bad"}],
            "pre_actions": [{"type": "function", "handler": pre_action_handler}],
            "functions": [self.schema("dup"), self.schema("dup")],
        }

        with self.assertRaises(FlowInitializationError) as context:
            await flow_manager.initialize(node)

        self.assertIn("Duplicate function 'dup'", str(context.exception))
        pre_action_handler.assert_not_awaited()
        self.assertEqual(get_advertised_tool_handlers(self.mock_worker), {})
