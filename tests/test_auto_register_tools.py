#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for automatic registration of tool handlers advertised in a context."""

import io
import types
import unittest
import warnings

from loguru import logger

from pipecat.adapters.llm.schemas.direct_function import tool_options
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import LLMContextFrame, StartFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import (
    FunctionCallFromLLM,
    FunctionCallParams,
    FunctionCallRegistryItem,
    LLMService,
)
from pipecat.utils.async_tool_cancellation import cancel_tool_name
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.workers.llm import LLMWorker, tool
from tests.frame_processor_helpers import frame_processor_setup


async def get_current_weather(params: FunctionCallParams, location: str, format: str):
    """Get the current weather.

    Args:
        location: The city and state, e.g. "San Francisco, CA".
        format: The temperature unit, "celsius" or "fahrenheit".
    """
    await params.result_callback({"conditions": "nice", "temperature": "75"})


async def get_restaurant_recommendation(params: FunctionCallParams, location: str):
    """Get a restaurant recommendation.

    Args:
        location: The city and state, e.g. "San Francisco, CA".
    """
    await params.result_callback({"name": "The Golden Dragon"})


@tool_options(cancel_on_interruption=False, timeout_secs=60)
async def end_call(params: FunctionCallParams, reason: str):
    """End the call.

    Args:
        reason: Why the call is ending.
    """
    await params.result_callback({"status": "ending"})


@tool_options(cancel_on_interruption=False)
async def async_task(params: FunctionCallParams, query: str):
    """Run an async task (cancel_on_interruption=False).

    Args:
        query: The task query.
    """
    await params.result_callback({"status": "done"})


@tool_options(cancel_on_interruption=False, cancellable_by_llm=True)
async def cancellable_task(params: FunctionCallParams, query: str):
    """A long-running task the LLM may cancel.

    Args:
        query: What to work on.
    """


@tool_options(cancel_on_interruption=False)
async def async_task_2(params: FunctionCallParams, query: str):
    """Run a second async task (cancel_on_interruption=False).

    Args:
        query: The task query.
    """
    await params.result_callback({"status": "done"})


async def lookup_order_handler(params: FunctionCallParams):
    """A classic (non-direct) handler bundled on a FunctionSchema."""
    await params.result_callback({"status": "shipped"})


def lookup_order_schema() -> FunctionSchema:
    """Build a handler-carrying FunctionSchema for ``lookup_order``."""
    return FunctionSchema(
        name="lookup_order",
        description="Look up an order.",
        properties={"order_id": {"type": "string"}},
        required=["order_id"],
        handler=lookup_order_handler,
    )


@tool_options(cancel_on_interruption=False, timeout_secs=60)
async def end_call_handler(params: FunctionCallParams):
    """A schema handler whose call options come from @tool_options."""
    await params.result_callback({"status": "ending"})


def end_call_schema() -> FunctionSchema:
    """Build a handler-carrying FunctionSchema for ``end_call``."""
    return FunctionSchema(
        name="end_call",
        description="End the call.",
        properties={},
        required=[],
        handler=end_call_handler,
    )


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

    def register_direct(self, handler, **kwargs):
        """Register a direct function explicitly, without the deprecation warning."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            self.register_direct_function(handler, **kwargs)

    def unregister_direct(self, handler):
        """Unregister a direct function explicitly, without the deprecation warning."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            self.unregister_direct_function(handler)


class ToolsTestCase(unittest.IsolatedAsyncioTestCase):
    """Runs each test against a set-up ToolsLLMService."""

    async def asyncSetUp(self):
        self.service = ToolsLLMService()
        await self.service.setup(frame_processor_setup(TaskManager()))

    async def asyncTearDown(self):
        await self.service.cleanup()


class TestToolsSchemaRetainsCallables(unittest.TestCase):
    def test_direct_function_and_schema_cannot_share_a_name(self):
        schema = FunctionSchema(
            name="get_current_weather", description="d", properties={}, required=[]
        )
        with self.assertRaisesRegex(ValueError, "Duplicate.*get_current_weather"):
            ToolsSchema(standard_tools=[get_current_weather, schema])

    def test_direct_functions_become_schemas_and_retain_wrappers(self):
        schema = FunctionSchema(name="advertise_only", description="d", properties={}, required=[])
        tools = ToolsSchema(standard_tools=[get_current_weather, schema])
        # Direct functions are advertised as FunctionSchemas...
        self.assertTrue(all(isinstance(t, FunctionSchema) for t in tools.standard_tools))
        self.assertEqual(
            {t.name for t in tools.standard_tools}, {"get_current_weather", "advertise_only"}
        )
        # ...and retained as wrappers so their handlers can be registered. A
        # FunctionSchema-only entry is advertise-only (no wrapper).
        self.assertEqual({w.name for w in tools.direct_functions}, {"get_current_weather"})


class TestLLMContextAcceptsList(unittest.TestCase):
    def test_context_accepts_bare_list(self):
        context = LLMContext(tools=[get_current_weather, get_restaurant_recommendation])
        self.assertIsInstance(context.tools, ToolsSchema)
        self.assertEqual(
            {t.name for t in context.tools.standard_tools},
            {"get_current_weather", "get_restaurant_recommendation"},
        )

    def test_set_tools_accepts_bare_list(self):
        context = LLMContext()
        context.set_tools([get_current_weather])
        self.assertEqual({t.name for t in context.tools.standard_tools}, {"get_current_weather"})

    def test_invalid_tools_type_raises(self):
        with self.assertRaises(TypeError):
            LLMContext(tools="not-a-tools-object")  # type: ignore[arg-type]


class TestAutoRegister(ToolsTestCase):
    async def test_auto_registers_with_defaults(self):
        await self.service.advertise([get_current_weather, get_restaurant_recommendation])
        self.assertTrue(self.service.has_function("get_current_weather"))
        self.assertTrue(self.service.has_function("get_restaurant_recommendation"))
        item = await self.service.registration("get_current_weather")
        self.assertTrue(item.cancel_on_interruption)
        self.assertIsNone(item.timeout_secs)

    async def test_auto_register_reads_decorator_options(self):
        await self.service.advertise([end_call])
        item = await self.service.registration("end_call")
        self.assertFalse(item.cancel_on_interruption)
        self.assertEqual(item.timeout_secs, 60)

    async def test_explicit_registration_not_clobbered(self):
        # Register explicitly with non-default options first.
        self.service.register_direct(
            get_current_weather, cancel_on_interruption=False, timeout_secs=99
        )
        await self.service.advertise([get_current_weather])
        item = await self.service.registration("get_current_weather")
        # The explicit registration's options survive (no clobber).
        self.assertFalse(item.cancel_on_interruption)
        self.assertEqual(item.timeout_secs, 99)

    async def test_function_schema_advertised_not_registered(self):
        schema = FunctionSchema(name="advertise_only", description="d", properties={}, required=[])
        await self.service.advertise([get_current_weather, schema])
        self.assertTrue(self.service.has_function("get_current_weather"))
        # 'advertise_only' has no handler; it must not be auto-registered.
        self.assertFalse(self.service.has_function("advertise_only"))

    async def test_no_tools_is_safe(self):
        await self.service.process_frame(
            LLMContextFrame(context=LLMContext()), FrameDirection.DOWNSTREAM
        )
        self.assertFalse(self.service.has_function("get_current_weather"))

    async def test_none_tools_is_safe(self):
        # Some callers (and realtime services in tests) hand the LLM service a
        # context whose ``tools`` is ``None`` rather than NOT_GIVEN. is_given(None)
        # is True, so this must be guarded explicitly.
        await self.service.advertise([get_current_weather])
        await self.service.process_frame(
            LLMContextFrame(context=types.SimpleNamespace(tools=None)),  # type: ignore[arg-type]
            FrameDirection.DOWNSTREAM,
        )
        # No tools advertised: the auto-registered handler is pruned.
        self.assertFalse(self.service.has_function("get_current_weather"))

    async def test_idempotent_across_repeated_contexts(self):
        await self.service.advertise([end_call])
        first = await self.service.registration("end_call")
        # A second pass must not change anything (and must not raise).
        await self.service.advertise([end_call])
        self.assertIs(await self.service.registration("end_call"), first)


class _ServiceWithOwnTools(LLMService):
    """A service configured with its own tools, as the realtime services are."""

    def _service_tools(self):
        return ToolsSchema(standard_tools=[lookup_order_schema()])


class TestServiceToolsRegisterOnStart(unittest.IsolatedAsyncioTestCase):
    """A service's own tools have their handlers registered as soon as it starts.

    A realtime service can run one of its configured tools before the first
    context frame reaches it, so the handlers cannot wait for that frame.
    """

    async def _start(self, service: LLMService) -> None:
        await service.setup(frame_processor_setup(TaskManager()))
        await service.start(StartFrame())

    async def test_service_tools_registered_on_start(self):
        service = _ServiceWithOwnTools()
        self.assertFalse(service.has_function("lookup_order"))

        await self._start(service)

        self.assertTrue(service.has_function("lookup_order"))

    async def test_start_without_service_tools_registers_nothing(self):
        service = LLMService()

        await self._start(service)

        self.assertFalse(service.has_function("lookup_order"))


class TestAutoRegisterSchemaHandlers(ToolsTestCase):
    """A FunctionSchema that carries a handler is auto-registered like a direct function."""

    async def test_schema_handler_is_registered_with_defaults(self):
        await self.service.advertise([lookup_order_schema()])
        item = await self.service.registration("lookup_order")
        self.assertIs(item.handler, lookup_order_handler)
        # An undecorated handler gets the classic defaults.
        self.assertTrue(item.cancel_on_interruption)
        self.assertIsNone(item.timeout_secs)

    async def test_schema_handler_reads_tool_options_decorator(self):
        await self.service.advertise([end_call_schema()])
        item = await self.service.registration("end_call")
        # Options come from @tool_options on the handler, just like a direct function.
        self.assertFalse(item.cancel_on_interruption)
        self.assertEqual(item.timeout_secs, 60)

    async def test_handlerless_schema_is_still_advertise_only(self):
        advertise_only = FunctionSchema(
            name="advertise_only", description="d", properties={}, required=[]
        )
        await self.service.advertise([advertise_only, lookup_order_schema()])
        self.assertFalse(self.service.has_function("advertise_only"))
        self.assertTrue(self.service.has_function("lookup_order"))

    async def test_deadvertised_schema_handler_is_pruned(self):
        await self.service.advertise([lookup_order_schema()])
        self.assertTrue(self.service.has_function("lookup_order"))
        # A new tool set that no longer advertises it drops the handler.
        await self.service.advertise([])
        self.assertFalse(self.service.has_function("lookup_order"))

    async def test_idempotent_across_repeated_contexts(self):
        await self.service.advertise([lookup_order_schema()])
        first = await self.service.registration("lookup_order")
        await self.service.advertise([lookup_order_schema()])
        self.assertIs(await self.service.registration("lookup_order"), first)

    async def test_user_tool_keeps_a_colliding_cancel_tool_name(self):
        schema = FunctionSchema(
            name=cancel_tool_name("cancellable_task"),
            description="d",
            properties={},
            required=[],
            handler=lookup_order_handler,
        )
        # A user tool of that name keeps it; the cancel tool is not advertised,
        # which leaves cancellable_task with no way to be stopped.
        await self.service.advertise([cancellable_task, schema])
        item = await self.service.registration(cancel_tool_name("cancellable_task"))
        self.assertIs(item.handler, lookup_order_handler)
        self.assertNotIn(
            cancel_tool_name("cancellable_task"), self.service.get_llm_adapter().builtin_tools
        )


class TestRedundantManualRegistrationWarning(ToolsTestCase):
    """Manually registering a handler the schema already carries warns, once."""

    def _capture_warnings(self):
        sink = io.StringIO()
        handler_id = logger.add(sink, level="WARNING", format="{message}")
        return sink, handler_id

    async def test_explicit_registration_wins_and_warns(self):
        async def explicit_handler(params: FunctionCallParams):
            await params.result_callback({})

        self.service.register_function("lookup_order", explicit_handler)
        sink, handler_id = self._capture_warnings()
        try:
            await self.service.advertise([lookup_order_schema()])
        finally:
            logger.remove(handler_id)
        # The explicit handler is left in place (the schema's handler doesn't clobber it).
        item = await self.service.registration("lookup_order")
        self.assertIs(item.handler, explicit_handler)
        self.assertIn("lookup_order", sink.getvalue())
        self.assertIn("unnecessary", sink.getvalue())

    async def test_warning_fires_once_across_repeated_syncs(self):
        async def explicit_handler(params: FunctionCallParams):
            await params.result_callback({})

        self.service.register_function("lookup_order", explicit_handler)
        sink, handler_id = self._capture_warnings()
        try:
            for _ in range(3):
                await self.service.advertise([lookup_order_schema()])
        finally:
            logger.remove(handler_id)
        # Sync runs per inference; the advisory must not repeat every turn.
        self.assertEqual(sink.getvalue().count("lookup_order"), 1)

    async def test_no_warning_for_advertise_only_schema(self):
        async def explicit_handler(params: FunctionCallParams):
            await params.result_callback({})

        # Classic pattern: register a handler and advertise a handlerless schema.
        self.service.register_function("advertise_only", explicit_handler)
        advertise_only = FunctionSchema(
            name="advertise_only", description="d", properties={}, required=[]
        )
        sink, handler_id = self._capture_warnings()
        try:
            await self.service.advertise([advertise_only])
        finally:
            logger.remove(handler_id)
        self.assertEqual(sink.getvalue(), "")


class TestUnregisterInteractionWithAutoRegister(ToolsTestCase):
    """A standalone unregister sticks; the advertised set doesn't resurrect it."""

    async def test_unregister_of_still_advertised_direct_function_sticks(self):
        # Unregistering a direct function that's still advertised must stick: the
        # next context frame must not auto-re-register it (a "zombie"), so calls
        # to it hit the missing-handler recovery path instead.
        await self.service.advertise([get_current_weather])
        self.service.unregister_direct(get_current_weather)
        self.assertFalse(self.service.has_function("get_current_weather"))
        await self.service.advertise([get_current_weather])
        self.assertFalse(self.service.has_function("get_current_weather"))

    async def test_unregister_of_still_advertised_schema_handler_sticks(self):
        # Same guarantee for a FunctionSchema-carried handler removed via
        # unregister_function.
        await self.service.advertise([lookup_order_schema()])
        self.service.unregister_function("lookup_order")
        await self.service.advertise([lookup_order_schema()])
        self.assertFalse(self.service.has_function("lookup_order"))

    async def test_explicit_reregister_overrides_suppression(self):
        # Explicitly registering again clears the suppression and survives the
        # next context frame.
        await self.service.advertise([get_current_weather])
        self.service.unregister_direct(get_current_weather)
        self.service.register_direct(get_current_weather)
        self.assertTrue(self.service.has_function("get_current_weather"))
        await self.service.advertise([get_current_weather])
        self.assertTrue(self.service.has_function("get_current_weather"))

    async def test_deadvertising_clears_suppression_so_readvertising_restores(self):
        # The suppression only holds while the tool stays advertised. Dropping it
        # from the tool set and advertising it again brings the handler back.
        await self.service.advertise([get_current_weather])
        self.service.unregister_direct(get_current_weather)
        await self.service.advertise([get_current_weather])
        self.assertFalse(self.service.has_function("get_current_weather"))
        # Drop it from the advertised set...
        await self.service.advertise([])
        # ...then advertise it again: it auto-registers afresh.
        await self.service.advertise([get_current_weather])
        self.assertTrue(self.service.has_function("get_current_weather"))


class TestRegisterFunctionOptionPrecedence(ToolsTestCase):
    """Explicit arg > @tool_options/@tool decorator > default.

    register_function and register_direct_function resolve the options the same
    way, so both registrars are exercised here. The timeout-specific edge cases
    are covered once, via the direct path.
    """

    # -- register_function --------------------------------------------------

    async def test_register_function_decorator_values_used_when_no_explicit_args(self):
        self.service.register_function("end_call", end_call_handler)  # decorated: False / 60
        item = await self.service.registration("end_call")
        self.assertFalse(item.cancel_on_interruption)
        self.assertEqual(item.timeout_secs, 60)

    async def test_register_function_defaults_used_for_undecorated_handler(self):
        async def handler(params: FunctionCallParams):
            await params.result_callback({})

        self.service.register_function("do_thing", handler)  # undecorated
        item = await self.service.registration("do_thing")
        self.assertTrue(item.cancel_on_interruption)
        self.assertIsNone(item.timeout_secs)

    async def test_register_function_explicit_arg_overrides_decorator(self):
        self.service.register_function("end_call", end_call_handler, cancel_on_interruption=True)
        item = await self.service.registration("end_call")
        self.assertTrue(item.cancel_on_interruption)  # explicit wins
        self.assertEqual(item.timeout_secs, 60)  # decorator still applies

    # -- register_direct_function -------------------------------------------

    async def test_register_direct_function_decorator_values_used_when_no_explicit_args(self):
        self.service.register_direct(end_call)  # decorated: False / 60
        item = await self.service.registration("end_call")
        self.assertFalse(item.cancel_on_interruption)
        self.assertEqual(item.timeout_secs, 60)

    async def test_register_direct_function_defaults_used_for_undecorated_function(self):
        self.service.register_direct(get_current_weather)  # undecorated
        item = await self.service.registration("get_current_weather")
        self.assertTrue(item.cancel_on_interruption)
        self.assertIsNone(item.timeout_secs)

    async def test_register_direct_function_explicit_arg_overrides_decorator(self):
        # Override one option explicitly; the other still comes from the decorator.
        self.service.register_direct(end_call, cancel_on_interruption=True)
        item = await self.service.registration("end_call")
        self.assertTrue(item.cancel_on_interruption)  # explicit wins
        self.assertEqual(item.timeout_secs, 60)  # decorator still applies

    async def test_register_direct_function_explicit_timeout_overrides_decorator(self):
        self.service.register_direct(end_call, timeout_secs=5)
        item = await self.service.registration("end_call")
        self.assertFalse(item.cancel_on_interruption)  # decorator still applies
        self.assertEqual(item.timeout_secs, 5)  # explicit wins

    async def test_register_direct_function_explicit_none_timeout_falls_back_to_decorator(self):
        # None means "not provided": it falls back to the decorator value rather
        # than forcing the global default past the decorator.
        self.service.register_direct(end_call, timeout_secs=None)
        item = await self.service.registration("end_call")
        self.assertEqual(item.timeout_secs, 60)


class TestAutoUnregisterFromToolSet(ToolsTestCase):
    """An LLMSetToolsFrame replacing the tool set prunes de-advertised handlers."""

    async def test_deadvertised_direct_function_is_unregistered(self):
        # Auto-register two from the initial context.
        await self.service.advertise([get_current_weather, end_call])
        self.assertTrue(self.service.has_function("get_current_weather"))
        self.assertTrue(self.service.has_function("end_call"))
        # A new tool set advertises only one of them.
        await self.service.advertise([get_current_weather])
        self.assertTrue(self.service.has_function("get_current_weather"))
        self.assertFalse(self.service.has_function("end_call"))

    async def test_readvertising_brings_handler_back(self):
        await self.service.advertise([end_call])
        await self.service.advertise([get_current_weather])
        self.assertFalse(self.service.has_function("end_call"))
        # Re-advertising registers it again (not blocked as "unregistered").
        await self.service.advertise([get_current_weather, end_call])
        self.assertTrue(self.service.has_function("end_call"))

    async def test_empty_tool_set_prunes_all(self):
        await self.service.advertise([get_current_weather, end_call])
        await self.service.advertise([])  # clear all tools
        self.assertFalse(self.service.has_function("get_current_weather"))
        self.assertFalse(self.service.has_function("end_call"))

    async def test_explicitly_registered_handler_is_not_pruned(self):
        # Explicit registration is outside the advertised-tool-set lifecycle.
        self.service.register_direct(get_current_weather)
        # A tool set that doesn't advertise it must not remove it.
        await self.service.advertise([end_call])
        self.assertTrue(self.service.has_function("get_current_weather"))
        self.assertTrue(self.service.has_function("end_call"))

    async def test_catch_all_handler_is_not_pruned(self):
        async def catch_all(params: FunctionCallParams):
            await params.result_callback({})

        self.service.register_function(None, catch_all)
        await self.service.advertise([end_call])
        await self.service.advertise([get_current_weather])
        # The de-advertised direct function is pruned, so the surviving
        # catch-all handles its calls.
        item = await self.service.registration("end_call")
        self.assertIs(item.handler, catch_all)


class TestDeprecatedExplicitRegistrationApi(ToolsTestCase):
    """register/unregister_direct_function are deprecated but still delegate."""

    async def test_register_direct_function_warns_and_registers(self):
        with self.assertWarns(DeprecationWarning):
            self.service.register_direct_function(end_call)
        # Still works, decorator options included.
        item = await self.service.registration("end_call")
        self.assertFalse(item.cancel_on_interruption)
        self.assertEqual(item.timeout_secs, 60)

    async def test_unregister_direct_function_warns_and_unregisters(self):
        self.service.register_direct(get_current_weather)
        with self.assertWarns(DeprecationWarning):
            self.service.unregister_direct_function(get_current_weather)
        self.assertFalse(self.service.has_function("get_current_weather"))


class TestToolDecoratorSharesAnnotation(ToolsTestCase):
    async def test_tool_sets_options_and_marker(self):
        class Worker(LLMWorker):
            @tool(cancel_on_interruption=False, timeout_secs=30)
            async def my_tool(self, params: FunctionCallParams, arg: str):
                """A tool.

                Args:
                    arg: An argument.
                """
                await params.result_callback({})

        worker = Worker("worker", llm=self.service)
        # The worker collects the marked method and registers it with its options.
        self.assertEqual([t.__name__ for t in worker.build_tools()], ["my_tool"])
        item = await self.service.registration("my_tool")
        self.assertFalse(item.cancel_on_interruption)
        self.assertEqual(item.timeout_secs, 30)

    async def test_tool_timeout_alias_is_deprecated_but_works(self):
        with self.assertWarns(DeprecationWarning):

            class Worker(LLMWorker):
                @tool(timeout=30)
                async def my_tool(self, params: FunctionCallParams, arg: str):
                    """A tool.

                    Args:
                        arg: An argument.
                    """
                    await params.result_callback({})

        Worker("worker", llm=self.service)
        # The deprecated alias still populates the canonical option.
        item = await self.service.registration("my_tool")
        self.assertEqual(item.timeout_secs, 30)


class TestReservedToolName(ToolsTestCase):
    """The built-in cancel tool name can't be registered by user code."""

    async def test_register_function_rejects_reserved_name(self):
        await self.service.advertise([cancellable_task])

        async def handler(params: FunctionCallParams):
            await params.result_callback({})

        with self.assertRaises(ValueError):
            self.service.register_function(cancel_tool_name("cancellable_task"), handler)

    async def test_register_direct_function_rejects_reserved_name(self):
        await self.service.advertise([cancellable_task])

        async def cancel_cancellable_task(params: FunctionCallParams):
            """A direct function whose name collides with an advertised cancel tool."""
            await params.result_callback({})

        with self.assertRaises(ValueError):
            self.service.register_direct(cancel_cancellable_task)


class TestClassicRegisterFunction(ToolsTestCase):
    """register_function (non-direct handlers): registration and removal.

    Option precedence is covered in TestRegisterFunctionOptionPrecedence.
    """

    async def _handler(self, params: FunctionCallParams):
        await params.result_callback({})

    async def test_registers_named_handler_with_options(self):
        self.service.register_function(
            "do_thing", self._handler, cancel_on_interruption=False, timeout_secs=12
        )
        item = await self.service.registration("do_thing")
        self.assertFalse(item.cancel_on_interruption)
        self.assertEqual(item.timeout_secs, 12)
        # Classic registrations are explicit, never advertised-set-managed.
        await self.service.advertise([])
        self.assertTrue(self.service.has_function("do_thing"))

    async def test_unregister_function_removes_handler(self):
        self.service.register_function("do_thing", self._handler)
        self.assertTrue(self.service.has_function("do_thing"))
        self.service.unregister_function("do_thing")
        self.assertFalse(self.service.has_function("do_thing"))


class TestAsyncToolCancellationPruning(ToolsTestCase):
    """The cancellation tools track the advertised set, in both directions."""

    async def test_withdrawn_when_the_cancellable_tool_is_pruned(self):
        await self.service.advertise([cancellable_task])
        self.assertTrue(self.service.has_function(cancel_tool_name("cancellable_task")))

        # Drop the only cancellable tool from the advertised set.
        await self.service.advertise([])
        self.assertFalse(self.service.has_function("cancellable_task"))
        self.assertFalse(self.service.has_function(cancel_tool_name("cancellable_task")))
        self.assertNotIn(
            cancel_tool_name("cancellable_task"), self.service.get_llm_adapter().builtin_tools
        )

    async def test_kept_while_a_cancellable_tool_remains(self):
        await self.service.advertise([cancellable_task, async_task])
        # Drop the async tool that never opted in; the cancellable one remains.
        await self.service.advertise([cancellable_task])
        self.assertFalse(self.service.has_function("async_task"))
        self.assertTrue(self.service.has_function(cancel_tool_name("cancellable_task")))

    async def test_absent_for_async_tools_that_did_not_opt_in(self):
        await self.service.advertise([async_task, async_task_2])
        self.assertFalse(self.service.has_function(cancel_tool_name("cancellable_task")))


class TestRebindChangedAdvertisedHandler(ToolsTestCase):
    """Re-advertising a name with a different handler rebinds the auto-registered entry.

    Regression test for the case where two consecutive advertised tool sets carry
    the same tool name but different handlers (e.g. a fresh per-node closure after
    a Flows transition). The new handler must take effect, not be silently dropped.
    """

    def _capture_debug(self):
        sink = io.StringIO()
        handler_id = logger.add(sink, level="DEBUG", format="{message}")
        return sink, handler_id

    @staticmethod
    def _named_direct_function(name: str, marker: str):
        """Build a distinct direct function advertised under ``name``."""

        async def fn(params: FunctionCallParams, value: str):
            """Do a thing.

            Args:
                value: A value.
            """
            await params.result_callback({"marker": marker})

        fn.__name__ = name
        return fn

    async def test_rebinds_changed_handler_for_still_advertised_direct_function(self):
        first = self._named_direct_function("switch", "A")
        second = self._named_direct_function("switch", "B")
        await self.service.advertise([first])
        self.assertIs((await self.service.registration("switch")).handler.function, first)
        # Re-advertise the same name with a different handler: it must rebind.
        await self.service.advertise([second])
        self.assertIs((await self.service.registration("switch")).handler.function, second)
        # Still managed by the advertised set, so it stays prunable.
        await self.service.advertise([])
        self.assertFalse(self.service.has_function("switch"))

    async def test_rebinds_changed_schema_handler_for_still_advertised_name(self):
        async def handler_a(params: FunctionCallParams):
            await params.result_callback({"marker": "A"})

        async def handler_b(params: FunctionCallParams):
            await params.result_callback({"marker": "B"})

        def schema(handler):
            return FunctionSchema(
                name="x", description="d", properties={}, required=[], handler=handler
            )

        await self.service.advertise([schema(handler_a)])
        self.assertIs((await self.service.registration("x")).handler, handler_a)
        # The issue's exact repro: same name, new handler on the next advertised set.
        await self.service.advertise([schema(handler_b)])
        self.assertIs((await self.service.registration("x")).handler, handler_b)
        await self.service.advertise([])
        self.assertFalse(self.service.has_function("x"))

    async def test_repeated_identical_schema_handler_does_not_churn(self):
        await self.service.advertise([lookup_order_schema()])
        sink, handler_id = self._capture_debug()
        try:
            # The handler object is unchanged across frames, so no rebind should happen.
            await self.service.advertise([lookup_order_schema()])
        finally:
            logger.remove(handler_id)
        item = await self.service.registration("lookup_order")
        self.assertIs(item.handler, lookup_order_handler)
        self.assertNotIn("rebound", sink.getvalue())

    async def test_explicit_registration_not_rebound_by_advertised_handler(self):
        async def explicit_handler(params: FunctionCallParams):
            await params.result_callback({})

        async def advertised_handler(params: FunctionCallParams):
            await params.result_callback({})

        def schema(handler):
            return FunctionSchema(
                name="lookup_order", description="d", properties={}, required=[], handler=handler
            )

        self.service.register_function("lookup_order", explicit_handler)
        sink = io.StringIO()
        handler_id = logger.add(sink, level="WARNING", format="{message}")
        try:
            await self.service.advertise([schema(advertised_handler)])
        finally:
            logger.remove(handler_id)
        # Explicit registration wins; the advertised handler does not rebind it.
        self.assertIs((await self.service.registration("lookup_order")).handler, explicit_handler)
        self.assertIn("unnecessary", sink.getvalue())
        # Nor does it make the explicit registration prunable.
        await self.service.advertise([])
        self.assertTrue(self.service.has_function("lookup_order"))


if __name__ == "__main__":
    unittest.main()
