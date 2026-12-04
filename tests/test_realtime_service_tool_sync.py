#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Realtime services auto-register handlers from their service-configured tools.

Some realtime services also accept tools configured directly on the service —
flat (Gemini Live ``tools=``, AWS Nova Sonic ``tools=``, Ultravox
``one_shot_selected_tools=``) or nested (the OpenAI/Grok/Inworld realtime
``session_properties.tools``) — as an alternative to advertising them through
the ``LLMContext``. The base service falls back to
``LLMService._service_tools()`` when the context advertises no tools, so a
handler bundled on a service-configured ``FunctionSchema`` (or a direct
function) registers without a separate ``register_function`` call, mirroring how
the base service syncs from the context's tools on every ``LLMContextFrame``.

Each service is imported with ``pytest.importorskip`` (per service, inside
``_service``) so a provider whose optional dependencies aren't installed is
skipped rather than failing collection for the whole module.
"""

import unittest
from unittest.mock import AsyncMock

import pytest

from pipecat.adapters.llm.schemas.direct_function import tool_options
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.processors.aggregators.llm_context import NOT_GIVEN, LLMContext
from pipecat.services.llm_service import FunctionCallParams


async def sample_handler(params: FunctionCallParams):
    """A sample handler bundled on a FunctionSchema."""
    await params.result_callback({})


@tool_options(cancel_on_interruption=False)
async def sample_async_handler(params: FunctionCallParams):
    """A sample async (non-interruptible) handler."""
    await params.result_callback({})


def _sample_schema(handler) -> FunctionSchema:
    return FunctionSchema(
        name="sample",
        description="A sample tool.",
        properties={},
        required=[],
        handler=handler,
    )


def _tools(handler) -> ToolsSchema:
    return ToolsSchema(standard_tools=[_sample_schema(handler)])


def _names(tools) -> set[str]:
    return {t.get("name") or t["function"]["name"] for t in tools}


def _run_on_context(service, context: LLMContext):
    """Put a service in a session that already runs on a context.

    A service built on ``RealtimeContextSync`` keeps its context there. The
    others keep it themselves.
    """
    context_sync = getattr(service, "_context_sync", None)
    if context_sync is not None:
        context_sync._context = context
    else:
        service._context = context


class _ServiceToolSyncTests:
    """Shared cases for services that auto-register their service-configured tools.

    Subclasses provide ``_service(tools)``, building the service with the given
    tools (a ``ToolsSchema``, a plain list of standard tools, or ``None``) wired
    into its tool parameter. They use ``pytest.importorskip`` so a service whose
    optional dependencies aren't installed is skipped rather than erroring.
    """

    def _service(self, tools):
        raise NotImplementedError

    async def test_service_schema_handler_registers(self):
        service = self._service(_tools(sample_handler))
        # An empty context (NOT_GIVEN tools) falls back to the service tools.
        service._sync_registered_tool_handlers(NOT_GIVEN)
        self.assertTrue(service.has_function("sample"))

    async def test_service_tool_list_registers(self):
        # The tool parameter accepts a plain list of standard tools, not just a
        # ToolsSchema; the handler still auto-registers.
        service = self._service([_sample_schema(sample_handler)])
        service._sync_registered_tool_handlers(NOT_GIVEN)
        self.assertTrue(service.has_function("sample"))

    async def test_service_async_tool_option_honored(self):
        service = self._service(_tools(sample_async_handler))
        service._sync_registered_tool_handlers(NOT_GIVEN)
        self.assertFalse(service._functions["sample"].cancel_on_interruption)

    async def test_no_service_tools_is_safe(self):
        service = self._service(None)
        service._sync_registered_tool_handlers(NOT_GIVEN)
        self.assertEqual(list(service._functions), [])


class TestRealtimeSessionTools(unittest.IsolatedAsyncioTestCase):
    """The tool set a realtime adapter settles for a session."""

    async def test_the_contexts_own_tools_win_and_built_ins_ride_along(self):
        mod = pytest.importorskip("pipecat.adapters.llm.services.open_ai_realtime_adapter")
        adapter = mod.OpenAIRealtimeLLMAdapter()
        adapter.builtin_tools["delegate"] = FunctionSchema(
            name="delegate", description="Delegate.", properties={}, required=[]
        )
        from_context = ToolsSchema(
            standard_tools=[
                FunctionSchema(name="from_context", description="c", properties={}, required=[])
            ]
        )
        service_tools = _tools(sample_handler)

        async def tools(context, service_tools):
            params = await adapter.get_llm_invocation_params(context, service_tools=service_tools)
            return _names(params["tools"])

        self.assertEqual(
            await tools(LLMContext(tools=from_context), service_tools),
            {"from_context", "delegate"},
        )
        self.assertEqual(await tools(LLMContext(), service_tools), {"sample", "delegate"})
        self.assertEqual(await tools(LLMContext(), None), {"delegate"})
        bare = await mod.OpenAIRealtimeLLMAdapter().get_llm_invocation_params(LLMContext())
        self.assertEqual(bare["tools"], [])


class _SessionUpdateToolPreservationTests:
    """Regression cases for services with a ``_send_session_update``.

    These services (OpenAI/Grok/Inworld realtime) convert their
    ``session_properties.tools`` from a ``ToolsSchema`` to the provider's list
    form when building a ``session.update``. That conversion must happen on a
    copy: mutating the stored ``session_properties`` would leave ``tools`` a
    list, so the next ``_service_tools()`` fallback no longer recognizes it
    and the bundled handler silently stops registering.
    """

    async def test_send_session_update_preserves_service_tools(self):
        service = self._service(_tools(sample_handler))
        service.send_client_event = AsyncMock()
        # Mirrors reality: session.created triggers a session.update before the
        # first (empty) context frame arrives.
        await service._send_session_update()
        # The stored ToolsSchema survives, so the empty-context fallback still
        # finds and registers the handler.
        self.assertIsInstance(service._settings.session_properties.tools, ToolsSchema)
        service._sync_registered_tool_handlers(NOT_GIVEN)
        self.assertTrue(service.has_function("sample"))

    async def test_built_in_tools_join_the_service_tools(self):
        service = self._service(_tools(sample_handler))
        service.send_client_event = AsyncMock()
        service.get_llm_adapter().builtin_tools["delegate"] = FunctionSchema(
            name="delegate", description="Delegate.", properties={}, required=[]
        )
        _run_on_context(service, LLMContext())

        await service._send_session_update()

        session = service.send_client_event.await_args.args[0].session
        self.assertEqual(_names(session.tools), {"sample", "delegate"})

    async def test_built_in_tools_are_sent_when_the_service_has_none(self):
        service = self._service(None)
        service.send_client_event = AsyncMock()
        service.get_llm_adapter().builtin_tools["delegate"] = FunctionSchema(
            name="delegate", description="Delegate.", properties={}, required=[]
        )
        _run_on_context(service, LLMContext())

        await service._send_session_update()

        session = service.send_client_event.await_args.args[0].session
        self.assertEqual(_names(session.tools), {"delegate"})

    async def test_session_properties_normalizes_tool_list(self):
        # A plain list passed to SessionProperties.tools is normalized to a
        # ToolsSchema by the field validator.
        service = self._service([_sample_schema(sample_handler)])
        self.assertIsInstance(service._settings.session_properties.tools, ToolsSchema)


class TestGeminiLiveServiceToolSync(_ServiceToolSyncTests, unittest.IsolatedAsyncioTestCase):
    def _service(self, tools):
        mod = pytest.importorskip("pipecat.services.google.gemini_live.llm")
        return mod.GeminiLiveLLMService(api_key="test-key", tools=tools)

    async def test_raw_dict_service_tools_register_nothing(self):
        # Gemini accepts provider-native dict tools, which carry no handler.
        service = self._service([{"function_declarations": []}])
        service._sync_registered_tool_handlers(NOT_GIVEN)
        self.assertEqual(list(service._functions), [])

    async def test_context_tools_take_precedence(self):
        service = self._service(
            ToolsSchema(
                standard_tools=[FunctionSchema("from_init", "d", {}, [], handler=sample_handler)]
            )
        )
        # When the context advertises tools, the service tools aren't used.
        service._sync_registered_tool_handlers(
            ToolsSchema(
                standard_tools=[FunctionSchema("from_context", "d", {}, [], handler=sample_handler)]
            )
        )
        self.assertTrue(service.has_function("from_context"))
        self.assertFalse(service.has_function("from_init"))


class TestAWSNovaSonicServiceToolSync(_ServiceToolSyncTests, unittest.IsolatedAsyncioTestCase):
    def _service(self, tools):
        mod = pytest.importorskip("pipecat.services.aws.nova_sonic.llm")
        return mod.AWSNovaSonicLLMService(
            secret_access_key="test", access_key_id="test", region="us-east-1", tools=tools
        )


class TestUltravoxServiceToolSync(_ServiceToolSyncTests, unittest.IsolatedAsyncioTestCase):
    def _service(self, tools):
        mod = pytest.importorskip("pipecat.services.ultravox.llm")
        return mod.UltravoxRealtimeLLMService(
            params=mod.OneShotInputParams(api_key="test-key", system_prompt="test"),
            one_shot_selected_tools=tools,
        )


class TestOpenAIRealtimeServiceToolSync(
    _ServiceToolSyncTests, _SessionUpdateToolPreservationTests, unittest.IsolatedAsyncioTestCase
):
    def _service(self, tools):
        mod = pytest.importorskip("pipecat.services.openai.realtime.llm")
        events = pytest.importorskip("pipecat.services.openai.realtime.events")
        sp = events.SessionProperties(tools=tools)
        return mod.OpenAIRealtimeLLMService(
            api_key="test-key",
            settings=mod.OpenAIRealtimeLLMService.Settings(session_properties=sp),
        )


class TestGrokRealtimeServiceToolSync(
    _ServiceToolSyncTests, _SessionUpdateToolPreservationTests, unittest.IsolatedAsyncioTestCase
):
    def _service(self, tools):
        mod = pytest.importorskip("pipecat.services.xai.realtime.llm")
        events = pytest.importorskip("pipecat.services.xai.realtime.events")
        sp = events.SessionProperties(tools=tools)
        return mod.GrokRealtimeLLMService(
            api_key="test-key",
            settings=mod.GrokRealtimeLLMService.Settings(session_properties=sp),
        )


class TestAzureVoiceLiveServiceToolSync(
    _ServiceToolSyncTests, _SessionUpdateToolPreservationTests, unittest.IsolatedAsyncioTestCase
):
    def _service(self, tools):
        mod = pytest.importorskip("pipecat.services.azure.voice_live.llm")
        events = pytest.importorskip("pipecat.services.azure.voice_live.events")
        sp = events.SessionProperties(tools=tools)
        return mod.AzureVoiceLiveLLMService(
            endpoint="https://my-resource.services.ai.azure.com",
            api_key="test-key",
            settings=mod.AzureVoiceLiveLLMService.Settings(session_properties=sp),
        )


class TestInworldRealtimeServiceToolSync(
    _ServiceToolSyncTests, _SessionUpdateToolPreservationTests, unittest.IsolatedAsyncioTestCase
):
    def _service(self, tools):
        mod = pytest.importorskip("pipecat.services.inworld.realtime.llm")
        events = pytest.importorskip("pipecat.services.inworld.realtime.events")
        sp = events.SessionProperties(tools=tools)
        return mod.InworldRealtimeLLMService(
            api_key="test-key",
            settings=mod.InworldRealtimeLLMService.Settings(session_properties=sp),
        )

    async def test_session_update_serializes_provider_data(self):
        mod = pytest.importorskip("pipecat.services.inworld.realtime.llm")
        events = pytest.importorskip("pipecat.services.inworld.realtime.events")
        provider_data = {"stt": {"voice_profile": True}}
        sp = events.SessionProperties(provider_data=provider_data)
        service = mod.InworldRealtimeLLMService(
            api_key="test-key",
            settings=mod.InworldRealtimeLLMService.Settings(session_properties=sp),
        )
        service._ws_send = AsyncMock()

        await service._send_session_update()

        message = service._ws_send.await_args.args[0]
        self.assertNotIn("provider_data", message["session"])
        self.assertEqual(
            message["session"]["providerData"],
            {
                "stt": {"voice_profile": True},
                "metadata": {"sdk": "pipecat-realtime"},
                "auto_tool_response": False,
            },
        )
        self.assertEqual(service._settings.session_properties.provider_data, provider_data)


if __name__ == "__main__":
    unittest.main()
