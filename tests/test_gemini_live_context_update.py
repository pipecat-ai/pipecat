#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for mid-session context updates in GeminiLiveLLMService.

Gemini 3.8 Live and newer models (including Gemini 4 Live and Gemini Live 1)
accept a ``context_update`` client message that replaces the system instruction
and/or the tool list of a live session, sent with
``AsyncSession.send_context_update`` (google-genai 2.33+). These tests run the
service through a real pipeline against a fake Live session and assert on the
context updates, reconnects, errors, and frames observed on the public API.
"""

import asyncio
import contextlib
import io
from collections.abc import Iterator
from typing import Any

import pytest
from google.genai.types import (
    LiveConnectConfig,
    LiveServerMessage,
    LiveServerSessionResumptionUpdate,
)
from loguru import logger

from pipecat.adapters.llm.schemas.direct_function import tool_options
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    LLMContextFrame,
    LLMMessagesAppendFrame,
    LLMSetToolsFrame,
    LLMUpdateSettingsFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker, WorkerParams
from pipecat.processors.aggregators.async_tool_messages import ASYNC_TOOL_INSTRUCTIONS
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.google.gemini_live import llm as llm_module
from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService
from pipecat.turns.user_stop.llm_turn_completion.llm_extension import (
    LLMTurnCompletionLLMExtension,
)
from pipecat.utils.asyncio.task_manager import TaskManager
from tests.gemini_live_helpers import (
    FakeLiveAPI,
    FakeLiveSession,
    LivePipeline,
    connection_closed,
    connection_dropped,
    wait_until,
)

DEFAULT_MODEL = "models/gemini-live-1"


class SessionWithoutContextUpdate:
    """Stands in for an ``AsyncSession`` class from an SDK older than 2.33."""


class ScriptedContextUpdateSession(FakeLiveSession):
    """FakeLiveSession whose ``send_context_update`` can fail once or block on an event."""

    def __init__(
        self,
        *,
        fail_first: Exception | None = None,
        block_until: asyncio.Event | None = None,
        fail_after_unblock: Exception | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.fail_first = fail_first
        self.block_until = block_until
        self.fail_after_unblock = fail_after_unblock
        self.update_started = asyncio.Event()
        self.context_update_calls = 0

    async def send_context_update(self, **kwargs):
        self.context_update_calls += 1
        self.sent.append(("context_update", kwargs))
        self.update_started.set()
        if self.block_until is not None:
            await self.block_until.wait()
            if self.fail_after_unblock is not None:
                raise self.fail_after_unblock
            return
        if self.fail_first is not None and self.context_update_calls == 1:
            raise self.fail_first
        if self.send_error:
            raise self.send_error


class GatedLiveAPI(FakeLiveAPI):
    """FakeLiveAPI whose first connect pauses until ``allow_connect`` is set."""

    def __init__(self, allow_connect: asyncio.Event, **kwargs):
        super().__init__(**kwargs)
        self.allow_connect = allow_connect
        self.connect_entered = asyncio.Event()

    @contextlib.asynccontextmanager
    async def connect(self, *, model: str, config: LiveConnectConfig):
        self.connect_entered.set()
        await self.allow_connect.wait()
        async with super().connect(model=model, config=config) as session:
            yield session


class UpstreamInjector(FrameProcessor):
    """Processor placed after the service to push upstream frames into it."""

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)

    async def send_upstream(self, frame: Frame):
        await self.push_frame(frame, FrameDirection.UPSTREAM)


def _schema(name: str, handler: Any = None) -> FunctionSchema:
    return FunctionSchema(
        name=name,
        description=f"{name} tool",
        properties={},
        required=[],
        handler=handler,
    )


def _tools(*names: str, with_handlers: bool = False) -> ToolsSchema:
    if with_handlers:

        async def _noop(params):
            pass

        return ToolsSchema(standard_tools=[_schema(n, handler=_noop) for n in names])
    return ToolsSchema(standard_tools=[_schema(n) for n in names])


def _declared_names(tools) -> list[str]:
    names = []
    for tool in tools or []:
        for decl in tool.get("function_declarations", []):
            names.append(decl["name"])
    return names


def _resumption_message(handle: str = "handle-1") -> LiveServerMessage:
    return LiveServerMessage(
        session_resumption_update=LiveServerSessionResumptionUpdate(
            new_handle=handle,
            resumable=True,
        )
    )


@contextlib.contextmanager
def _warnings() -> Iterator[io.StringIO]:
    sink = io.StringIO()
    handler_id = logger.add(sink, level="WARNING", format="{message}")
    try:
        yield sink
    finally:
        logger.remove(handler_id)


def _service(
    live: FakeLiveAPI,
    model: str = DEFAULT_MODEL,
    system_instruction: str | None = None,
    **kwargs,
) -> GeminiLiveLLMService:
    return live.service(
        settings=GeminiLiveLLMService.Settings(
            model=model,
            system_instruction=system_instruction,
        ),
        **kwargs,
    )


async def _start_with_context(
    live: FakeLiveAPI,
    pipeline: LivePipeline,
    context: LLMContext,
    *,
    expect_reconnect: bool = False,
):
    """Wait for initial connect, send the first context, and wait for it to settle."""
    await live.connected(attempts=1)
    await pipeline.send(LLMContextFrame(context=context))
    if expect_reconnect:
        await live.connected(attempts=2)
    await pipeline.send()


# ---------------------------------------------------------------------------
# Capability detection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model,expected",
    [
        ("models/gemini-live-1", True),
        ("models/gemini-4-live", True),
        ("models/gemini-3.8-live", True),
        ("gemini-3.8-live-extended-thinking", True),
        ("tunedModels/gemini-voice-agent-2", True),
        ("models/gemini-3.5-flash-live", False),
        ("models/gemini-3.1-flash-live-preview", False),
        ("models/gemini-2.5-flash-native-audio-preview-12-2025", False),
        ("gemini-live-2.5-flash-native-audio", False),
        ("models/gemini-2.0-flash-live-001", False),
    ],
)
async def test_context_update_support_by_model(model, expected):
    """Gemini 3.8 Live and newer (including versionless gemini-live-1) update in place."""
    live = FakeLiveAPI()
    service = _service(live, model=model, system_instruction="Be brief.")
    context = LLMContext(
        messages=[{"role": "user", "content": "hi"}],
        tools=_tools("get_weather"),
    )
    pipeline = LivePipeline(service)
    async with pipeline.running():
        await _start_with_context(live, pipeline, context, expect_reconnect=not expected)
        context.set_tools(_tools("book_table"))
        await pipeline.send(LLMSetToolsFrame(tools=_tools("book_table")))

    if expected:
        assert live.attempts == 1
        updates = live.session.context_updates()
        assert [_declared_names(u["tools"]) for u in updates] == [
            ["get_weather"],
            ["book_table"],
        ]
    else:
        assert live.attempts == 2
        assert all(not s.context_updates() for s in live.sessions)


@pytest.mark.asyncio
async def test_no_context_update_on_an_older_sdk(monkeypatch):
    monkeypatch.setattr(llm_module, "AsyncSession", SessionWithoutContextUpdate)
    live = FakeLiveAPI()
    service = _service(live, system_instruction="Be brief.")
    context = LLMContext(
        messages=[{"role": "user", "content": "hi"}],
        tools=_tools("get_weather"),
    )
    pipeline = LivePipeline(service)
    async with pipeline.running():
        await _start_with_context(live, pipeline, context, expect_reconnect=True)
        context.set_tools(_tools("book_table"))
        await pipeline.send(LLMSetToolsFrame(tools=_tools("book_table")))

    assert live.attempts == 2
    assert all(not s.context_updates() for s in live.sessions)


# ---------------------------------------------------------------------------
# Tool updates
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_set_tools_frame_sends_only_the_new_tools():
    live = FakeLiveAPI()
    service = _service(live, system_instruction="Be brief.")
    context = LLMContext(
        messages=[{"role": "user", "content": "hi"}],
        tools=_tools("get_weather"),
    )
    pipeline = LivePipeline(service)
    async with pipeline.running():
        await _start_with_context(live, pipeline, context)
        live.session.sent.clear()

        new_tools = _tools("get_weather", "book_table")
        context.set_tools(new_tools)
        await pipeline.send(LLMSetToolsFrame(tools=new_tools))

    (update,) = live.session.context_updates()
    assert set(update) == {"tools"}
    assert _declared_names(update["tools"]) == ["get_weather", "book_table"]


@pytest.mark.asyncio
async def test_removing_every_tool_sends_an_empty_list():
    live = FakeLiveAPI()
    service = _service(live)
    context = LLMContext(
        messages=[{"role": "user", "content": "hi"}],
        tools=_tools("get_weather"),
    )
    pipeline = LivePipeline(service)
    async with pipeline.running():
        await _start_with_context(live, pipeline, context)
        live.session.sent.clear()

        context.set_tools(ToolsSchema(standard_tools=[]))
        await pipeline.send(LLMSetToolsFrame(tools=[]))
        # A second identical empty update sends nothing further.
        await pipeline.send(LLMSetToolsFrame(tools=[]))

    assert live.session.context_updates() == [{"tools": []}]


@pytest.mark.asyncio
async def test_unchanged_tools_send_nothing():
    live = FakeLiveAPI()
    service = _service(live)
    context = LLMContext(
        messages=[{"role": "user", "content": "hi"}],
        tools=_tools("get_weather"),
    )
    pipeline = LivePipeline(service)
    async with pipeline.running():
        await _start_with_context(live, pipeline, context)
        live.session.sent.clear()

        await pipeline.send(LLMSetToolsFrame(tools=_tools("get_weather")))

    assert live.session.context_updates() == []


@pytest.mark.asyncio
async def test_older_models_keep_their_tools_and_warn_once():
    live = FakeLiveAPI()
    service = _service(live, model="models/gemini-2.5-flash-native-audio-preview-12-2025")
    context = LLMContext(
        messages=[{"role": "user", "content": "hi"}],
        tools=_tools("get_weather", with_handlers=True),
    )
    pipeline = LivePipeline(service)
    with _warnings() as warnings:
        async with pipeline.running():
            await _start_with_context(live, pipeline, context, expect_reconnect=True)
            assert service.has_function("get_weather")

            new_tools = _tools("book_table", with_handlers=True)
            context.set_tools(new_tools)
            await pipeline.send(LLMSetToolsFrame(tools=new_tools))
            await pipeline.send(LLMSetToolsFrame(tools=new_tools))

            # The session still advertises the old tools, so their handlers stay
            # until the next context frame.
            assert service.has_function("get_weather")
            assert not service.has_function("book_table")

    assert all(not s.context_updates() for s in live.sessions)
    assert warnings.getvalue().count("can't change") == 1


@pytest.mark.asyncio
async def test_set_tools_frame_is_pushed_on():
    live = FakeLiveAPI()
    service = _service(live)
    context = LLMContext(
        messages=[{"role": "user", "content": "hi"}],
        tools=_tools("get_weather"),
    )
    pipeline = LivePipeline(service)
    frame = LLMSetToolsFrame(tools=_tools("get_weather"))
    async with pipeline.running():
        await _start_with_context(live, pipeline, context)
        await pipeline.send(frame)

    assert pipeline.downstream.of_type(LLMSetToolsFrame) == [frame]


@pytest.mark.asyncio
async def test_set_tools_frame_syncs_tool_handlers():
    live = FakeLiveAPI()
    service = _service(live)
    context = LLMContext(
        messages=[{"role": "user", "content": "hi"}],
        tools=_tools("get_weather", with_handlers=True),
    )
    pipeline = LivePipeline(service)
    async with pipeline.running():
        await _start_with_context(live, pipeline, context)
        assert service.has_function("get_weather")

        new_tools = _tools("book_table", with_handlers=True)
        context.set_tools(new_tools)
        await pipeline.send(LLMSetToolsFrame(tools=new_tools))

        assert service.has_function("book_table")
        assert not service.has_function("get_weather")


@pytest.mark.asyncio
async def test_empty_context_tools_fall_back_to_init_tools():
    live = FakeLiveAPI()
    service = _service(live, tools=_tools("init_tool"))
    context = LLMContext(
        messages=[{"role": "user", "content": "hi"}],
        tools=_tools("get_weather"),
    )
    pipeline = LivePipeline(service)
    async with pipeline.running():
        await _start_with_context(live, pipeline, context)
        live.session.sent.clear()

        context.set_tools(ToolsSchema(standard_tools=[]))
        await pipeline.send(LLMSetToolsFrame(tools=[]))

    (update,) = live.session.context_updates()
    assert _declared_names(update["tools"]) == ["init_tool"]


@pytest.mark.asyncio
async def test_tool_updates_do_not_convert_the_conversation(monkeypatch):
    live = FakeLiveAPI()
    service = _service(live)
    context = LLMContext(
        messages=[{"role": "user", "content": "hi"}],
        tools=_tools("get_weather"),
    )
    pipeline = LivePipeline(service)
    async with pipeline.running():
        await _start_with_context(live, pipeline, context)
        live.session.sent.clear()

        async def fail(*args, **kwargs):
            raise AssertionError("the conversation must not be converted")

        monkeypatch.setattr(service.get_llm_adapter(), "get_llm_invocation_params", fail)

        context.set_tools(_tools("book_table"))
        await pipeline.send(LLMSetToolsFrame(tools=_tools("book_table")))

    (update,) = live.session.context_updates()
    assert _declared_names(update["tools"]) == ["book_table"]


# ---------------------------------------------------------------------------
# System instruction & extension updates
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_system_instruction_setting_updates_the_session():
    live = FakeLiveAPI()
    service = _service(live, system_instruction="Be brief.")
    context = LLMContext(messages=[{"role": "user", "content": "hi"}])
    pipeline = LivePipeline(service)
    async with pipeline.running():
        await _start_with_context(live, pipeline, context)
        live.session.sent.clear()

        await pipeline.send(
            LLMUpdateSettingsFrame(
                delta=GeminiLiveLLMService.Settings(system_instruction="Speak like a pirate.")
            )
        )
        # Kept for new sessions too, so a later fresh connect sets it up.
        live.session.deliver(connection_dropped())
        await live.connected(attempts=2)

    assert live.sessions[0].context_updates() == [{"system_instruction": "Speak like a pirate."}]
    assert live.configs[1].system_instruction == "Speak like a pirate."


@pytest.mark.asyncio
async def test_system_instruction_update_preserves_composed_addons():
    live = FakeLiveAPI()
    service = _service(live, system_instruction="Be brief.")
    context = LLMContext(messages=[{"role": "user", "content": "hi"}])
    pipeline = LivePipeline(service)
    async with pipeline.running():
        await _start_with_context(live, pipeline, context)
        service.append_system_instruction("UI GUIDE TEXT")
        live.session.sent.clear()

        await pipeline.send(
            LLMUpdateSettingsFrame(
                delta=GeminiLiveLLMService.Settings(system_instruction="Be warm.")
            )
        )

    assert live.session.context_updates() == [{"system_instruction": "Be warm.\n\nUI GUIDE TEXT"}]


@pytest.mark.asyncio
async def test_extension_setting_updates_composed_instruction():
    live = FakeLiveAPI()
    service = _service(live, system_instruction="Be brief.")
    context = LLMContext(messages=[{"role": "user", "content": "hi"}])
    pipeline = LivePipeline(service)
    with _warnings() as warnings:
        async with pipeline.running():
            await _start_with_context(live, pipeline, context)
            live.session.sent.clear()

            await pipeline.send(
                LLMUpdateSettingsFrame(
                    delta=GeminiLiveLLMService.Settings(extensions=[LLMTurnCompletionLLMExtension])
                )
            )

    (update,) = live.session.context_updates()
    assert update["system_instruction"].startswith("Be brief.")
    assert update["system_instruction"] != "Be brief."
    assert "not currently supported" not in warnings.getvalue()


@pytest.mark.asyncio
async def test_set_tools_with_async_handler_updates_composed_instruction():
    live = FakeLiveAPI()
    service = _service(live, system_instruction="Be brief.")
    context = LLMContext(messages=[{"role": "user", "content": "hi"}])
    pipeline = LivePipeline(service)

    @tool_options(cancel_on_interruption=False)
    async def check_order(params):
        pass

    async_tool = FunctionSchema(
        name="check_order",
        description="Check an order in the background.",
        properties={},
        required=[],
        handler=check_order,
    )
    new_tools = ToolsSchema(standard_tools=[async_tool])

    async with pipeline.running():
        await _start_with_context(live, pipeline, context)
        live.session.sent.clear()

        context.set_tools(new_tools)
        await pipeline.send(LLMSetToolsFrame(tools=new_tools))

    (update,) = live.session.context_updates()
    assert _declared_names(update["tools"]) == ["check_order"]
    assert update["system_instruction"].startswith("Be brief.")
    assert ASYNC_TOOL_INSTRUCTIONS in update["system_instruction"]


@pytest.mark.asyncio
async def test_clearing_the_system_instruction_sends_nothing():
    live = FakeLiveAPI()
    service = _service(live, system_instruction="Be brief.")
    context = LLMContext(messages=[{"role": "user", "content": "hi"}])
    pipeline = LivePipeline(service)
    async with pipeline.running():
        await _start_with_context(live, pipeline, context)
        live.session.sent.clear()

        await pipeline.send(
            LLMUpdateSettingsFrame(delta=GeminiLiveLLMService.Settings(system_instruction=None))
        )

    assert live.session.context_updates() == []


@pytest.mark.asyncio
async def test_older_models_still_warn_about_system_instruction():
    live = FakeLiveAPI()
    service = _service(
        live,
        model="models/gemini-3.5-flash-live",
        system_instruction="Be brief.",
    )
    context = LLMContext(messages=[{"role": "user", "content": "hi"}])
    pipeline = LivePipeline(service)
    with _warnings() as warnings:
        async with pipeline.running():
            await _start_with_context(live, pipeline, context)
            live.session.sent.clear()

            await pipeline.send(
                LLMUpdateSettingsFrame(
                    delta=GeminiLiveLLMService.Settings(system_instruction="Speak like a pirate.")
                )
            )

    assert live.session.context_updates() == []
    assert "system_instruction" in warnings.getvalue()


@pytest.mark.asyncio
async def test_updated_context_sends_its_new_tools_before_the_turn():
    live = FakeLiveAPI()
    service = _service(live, system_instruction="Be brief.")
    injector = UpstreamInjector()
    context = LLMContext(
        messages=[{"role": "user", "content": "hi"}],
        tools=_tools("greet_guest"),
    )
    pipeline = LivePipeline(service, processors=[injector])
    async with pipeline.running():
        await _start_with_context(live, pipeline, context)
        await pipeline.send(
            LLMMessagesAppendFrame(messages=[{"role": "user", "content": "next step"}])
        )
        live.session.sent.clear()

        # A Pipecat Flows node transition swaps the context's tools and asks for inference.
        new_context = LLMContext(
            messages=[{"role": "user", "content": "next step"}],
            tools=_tools("take_order"),
        )
        await injector.send_upstream(LLMContextFrame(context=new_context))
        await pipeline.send()

    kinds = [kind for kind, _ in live.session.sent]
    assert kinds[:2] == ["context_update", "client_content"]
    assert set(live.session.sent[0][1]) == {"tools"}
    assert _declared_names(live.session.sent[0][1]["tools"]) == ["take_order"]
    assert live.session.sent[1][1] == {"turn_complete": True}


# ---------------------------------------------------------------------------
# Initial context, session readiness, reconnects, and error handling
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_initial_context_tools_update_the_session_instead_of_reconnecting():
    live = FakeLiveAPI()
    service = _service(live, system_instruction="Be brief.")
    context = LLMContext(
        messages=[{"role": "user", "content": "hi"}],
        tools=_tools("get_weather"),
    )
    pipeline = LivePipeline(service)
    async with pipeline.running():
        await _start_with_context(live, pipeline, context)

    assert live.attempts == 1
    (update,) = live.session.context_updates()
    assert set(update) == {"tools"}
    assert _declared_names(update["tools"]) == ["get_weather"]


@pytest.mark.asyncio
async def test_initial_context_tools_still_reconnect_older_models():
    live = FakeLiveAPI()
    service = _service(
        live,
        model="models/gemini-3.5-flash-live",
        system_instruction="Be brief.",
    )
    context = LLMContext(
        messages=[{"role": "user", "content": "hi"}],
        tools=_tools("get_weather"),
    )
    pipeline = LivePipeline(service)
    async with pipeline.running():
        await _start_with_context(live, pipeline, context, expect_reconnect=True)

    assert live.attempts == 2
    assert _declared_names(live.configs[1].tools) == ["get_weather"]
    assert all(not s.context_updates() for s in live.sessions)


@pytest.mark.asyncio
async def test_initial_context_system_message_still_reconnects():
    live = FakeLiveAPI()
    service = _service(live)  # no system_instruction setting
    context = LLMContext(
        messages=[
            {"role": "system", "content": "You are a pirate."},
            {"role": "user", "content": "hi"},
        ]
    )
    pipeline = LivePipeline(service)
    with pytest.warns(DeprecationWarning):
        async with pipeline.running():
            await _start_with_context(live, pipeline, context, expect_reconnect=True)

    assert live.attempts == 2
    assert live.configs[1].system_instruction == "You are a pirate."
    assert all(not s.context_updates() for s in live.sessions)


@pytest.mark.asyncio
async def test_context_that_arrives_before_the_session_is_ready():
    allow_connect = asyncio.Event()
    live = GatedLiveAPI(allow_connect)
    service = _service(live, system_instruction="Be brief.")
    context = LLMContext(
        messages=[{"role": "user", "content": "hi"}],
        tools=_tools("get_weather"),
    )
    pipeline = LivePipeline(service)
    async with pipeline.running():
        await asyncio.wait_for(live.connect_entered.wait(), timeout=5)
        await pipeline.send(LLMContextFrame(context=context))
        allow_connect.set()
        await live.connected(attempts=1)
        await wait_until(
            lambda: bool(live.session.context_updates()),
            "the deferred context update to be sent once connected",
        )

    assert live.attempts == 1
    (update,) = live.session.context_updates()
    assert set(update) == {"tools"}
    assert _declared_names(update["tools"]) == ["get_weather"]


@pytest.mark.asyncio
async def test_resumed_session_gets_the_current_context_again():
    live = FakeLiveAPI()
    service = _service(live, system_instruction="Be brief.", tools=_tools("get_weather"))
    context = LLMContext(messages=[{"role": "user", "content": "hi"}])
    pipeline = LivePipeline(service)
    async with pipeline.running():
        await _start_with_context(live, pipeline, context)
        live.session.deliver(_resumption_message("handle-1"))
        await live.session.handled()

        # Mid-session updates change what the server holds...
        context.set_tools(_tools("book_table"))
        await pipeline.send(LLMSetToolsFrame(tools=_tools("book_table")))
        await pipeline.send(
            LLMUpdateSettingsFrame(
                delta=GeminiLiveLLMService.Settings(system_instruction="Be warm.")
            )
        )
        assert len(live.sessions[0].context_updates()) == 2

        # ...but resuming the session handle restores its original setup,
        # so the resumed session receives both current fields again.
        live.session.deliver(connection_dropped())
        await live.connected(attempts=2)
        await wait_until(
            lambda: bool(live.sessions[1].context_updates()),
            "the resumed session to receive current context",
        )

    assert live.configs[1].session_resumption is not None
    assert live.configs[1].session_resumption.handle == "handle-1"
    (resumed_update,) = live.sessions[1].context_updates()
    assert resumed_update["system_instruction"] == "Be warm."
    assert _declared_names(resumed_update["tools"]) == ["book_table"]


@pytest.mark.asyncio
async def test_resumed_session_without_updates_sends_nothing():
    live = FakeLiveAPI()
    service = _service(live, system_instruction="Be brief.", tools=_tools("get_weather"))
    context = LLMContext(messages=[{"role": "user", "content": "hi"}])
    pipeline = LivePipeline(service)
    async with pipeline.running():
        await _start_with_context(live, pipeline, context)
        live.session.deliver(_resumption_message("handle-1"))
        await live.session.handled()

        live.session.deliver(connection_dropped())
        await live.connected(attempts=2)
        await pipeline.send()

    assert live.configs[1].session_resumption is not None
    assert live.configs[1].session_resumption.handle == "handle-1"
    assert live.sessions[1].context_updates() == []


@pytest.mark.asyncio
async def test_queued_tool_updates_keep_handlers_and_session_in_sync():
    live = FakeLiveAPI()
    service = _service(live)
    initial_tools = _tools("initial_tool", with_handlers=True)
    first_tools = _tools("first_tool", with_handlers=True)
    second_tools = _tools("second_tool", with_handlers=True)
    context = LLMContext(
        messages=[{"role": "user", "content": "hi"}],
        tools=initial_tools,
    )
    pipeline = LivePipeline(service)
    async with pipeline.running():
        await _start_with_context(live, pipeline, context)
        live.session.sent.clear()

        # Simulate the user aggregator having already written a newer queued
        # tool set into the shared mutable context before the service handles
        # the first LLMSetToolsFrame.
        context.set_tools(second_tools)
        await pipeline.send(LLMSetToolsFrame(tools=first_tools))

        assert service.has_function("first_tool")
        assert not service.has_function("second_tool")
        assert [_declared_names(u["tools"]) for u in live.session.context_updates()] == [
            ["first_tool"]
        ]

        # Simulate the assistant aggregator reverting the shared mutable context
        # to the earlier forwarded frame right before the service handles the
        # second LLMSetToolsFrame.
        context.set_tools(first_tools)
        await pipeline.send(LLMSetToolsFrame(tools=second_tools))

        assert service.has_function("second_tool")
        assert not service.has_function("first_tool")

    assert [_declared_names(u["tools"]) for u in live.session.context_updates()] == [
        ["first_tool"],
        ["second_tool"],
    ]


@pytest.mark.asyncio
async def test_queued_tool_updates_with_context_aggregator_pair():
    live = FakeLiveAPI()
    service = _service(live)
    initial_tools = _tools("initial_tool", with_handlers=True)
    first_tools = _tools("first_tool", with_handlers=True)
    second_tools = _tools("second_tool", with_handlers=True)
    context = LLMContext(
        messages=[{"role": "user", "content": "hi"}],
        tools=initial_tools,
    )
    user_agg, assistant_agg = LLMContextAggregatorPair(context)
    worker = PipelineWorker(
        Pipeline([user_agg, service, assistant_agg]),
        cancel_on_idle_timeout=False,
        enable_rtvi=False,
    )
    started = asyncio.Event()

    @worker.event_handler("on_pipeline_started")
    async def on_pipeline_started(worker, frame):
        started.set()

    run = asyncio.create_task(worker.run(WorkerParams(task_manager=TaskManager())))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        await live.connected()
        await worker.queue_frame(LLMContextFrame(context=context))
        assert await worker.flush_pipeline()
        live.session.sent.clear()

        # Queue two tool changes back-to-back without awaiting between them.
        await worker.queue_frame(LLMSetToolsFrame(tools=first_tools))
        await worker.queue_frame(LLMSetToolsFrame(tools=second_tools))
        assert await worker.flush_pipeline()

        assert service.has_function("second_tool")
        assert not service.has_function("first_tool")
        assert not service.has_function("initial_tool")
    finally:
        if not run.done():
            await worker.cancel()
        await run

    assert isinstance(context.tools, ToolsSchema)
    assert [t.name for t in context.tools.standard_tools] == ["second_tool"]
    assert [_declared_names(u["tools"]) for u in live.session.context_updates()] == [
        ["first_tool"],
        ["second_tool"],
    ]


@pytest.mark.asyncio
async def test_failed_update_does_not_mark_state_applied():
    session = ScriptedContextUpdateSession(fail_first=connection_closed())
    live = FakeLiveAPI(script=lambda attempt: session if attempt == 1 else FakeLiveSession())
    service = _service(live, tools=_tools("get_weather"))
    context = LLMContext(messages=[{"role": "user", "content": "hi"}])
    pipeline = LivePipeline(service)
    async with pipeline.running():
        await _start_with_context(live, pipeline, context)

        await pipeline.send(LLMSetToolsFrame(tools=_tools("book_table")))
        assert pipeline.upstream.count(ErrorFrame) == 1
        assert not service.is_usable

        # Under CONTINUE policy, the failed update did not advance applied state,
        # so a later identical update still sends it, and once succeeded a third
        # identical update is a no-op.
        await pipeline.send(LLMSetToolsFrame(tools=_tools("book_table")))
        await pipeline.send(LLMSetToolsFrame(tools=_tools("book_table")))

    assert len(session.context_updates()) == 2
    assert _declared_names(session.context_updates()[1]["tools"]) == ["book_table"]


@pytest.mark.asyncio
async def test_failed_initial_context_update_does_not_seed_session():
    session = ScriptedContextUpdateSession(fail_first=connection_closed())
    live = FakeLiveAPI(script=lambda attempt: session if attempt == 1 else FakeLiveSession())
    service = _service(live, system_instruction="Be brief.")
    context = LLMContext(
        messages=[{"role": "user", "content": "hi"}],
        tools=_tools("book_table"),
    )
    pipeline = LivePipeline(service)
    async with pipeline.running():
        await live.connected()
        await pipeline.send(LLMContextFrame(context=context))

        assert pipeline.upstream.count(ErrorFrame) == 1
        assert not service.is_usable

    assert len(session.context_updates()) == 1
    assert session.client_contents() == []
    assert session.realtime_inputs() == []


@pytest.mark.asyncio
async def test_failed_updated_context_update_does_not_complete_turn():
    session = ScriptedContextUpdateSession(fail_first=connection_closed())
    live = FakeLiveAPI(script=lambda attempt: session if attempt == 1 else FakeLiveSession())
    service = _service(live, system_instruction="Be brief.", tools=_tools("greet_guest"))
    injector = UpstreamInjector()
    context = LLMContext(
        messages=[{"role": "user", "content": "hi"}],
        tools=_tools("greet_guest"),
    )
    pipeline = LivePipeline(service, processors=[injector])
    async with pipeline.running():
        await _start_with_context(live, pipeline, context)
        await pipeline.send(
            LLMMessagesAppendFrame(messages=[{"role": "user", "content": "next step"}])
        )
        session.sent.clear()

        new_context = LLMContext(
            messages=[{"role": "user", "content": "next step"}],
            tools=_tools("take_order"),
        )
        await injector.send_upstream(LLMContextFrame(context=new_context))
        await pipeline.send()

        assert pipeline.upstream.count(ErrorFrame) == 1
        assert not service.is_usable

    assert len(session.context_updates()) == 1
    assert session.client_contents() == []
    assert session.realtime_inputs() == []


@pytest.mark.asyncio
async def test_failed_resume_context_update_keeps_realtime_input_closed():
    first_session = FakeLiveSession()
    resumed_session = ScriptedContextUpdateSession(fail_first=connection_closed())
    live = FakeLiveAPI(script=lambda attempt: first_session if attempt == 1 else resumed_session)
    service = _service(live, system_instruction="Be brief.")
    context = LLMContext(messages=[{"role": "user", "content": "hi"}])
    pipeline = LivePipeline(service)
    async with pipeline.running():
        await _start_with_context(live, pipeline, context)
        first_session.deliver(_resumption_message("handle-1"))
        await first_session.handled()

        await pipeline.send(
            LLMUpdateSettingsFrame(
                delta=GeminiLiveLLMService.Settings(system_instruction="Speak like a pirate.")
            )
        )

        # Drop the connection so attempt 2 resumes with handle-1 and tries to
        # replay the changed instruction, which fails.
        first_session.deliver(connection_dropped())
        await live.connected(attempts=2)
        await wait_until(
            lambda: pipeline.upstream.count(ErrorFrame) == 1,
            "failed resume context update to report an error",
        )

        # Realtime audio must not be admitted while the resumed session failed
        # to reconcile its updated instructions.
        await pipeline.send(
            InputAudioRawFrame(audio=b"\0\0" * 160, sample_rate=16000, num_channels=1)
        )
        assert not service.is_usable

    assert len(resumed_session.context_updates()) == 1
    assert resumed_session.realtime_inputs() == []


@pytest.mark.asyncio
async def test_an_update_in_flight_when_the_session_is_replaced():
    release = asyncio.Event()
    old_session = ScriptedContextUpdateSession(block_until=release)
    new_session = FakeLiveSession()
    live = FakeLiveAPI(script=lambda attempt: old_session if attempt == 1 else new_session)
    service = _service(live, system_instruction="Be brief.", tools=_tools("get_weather"))
    context = LLMContext(messages=[{"role": "user", "content": "hi"}])
    pipeline = LivePipeline(service)
    async with pipeline.running():
        await _start_with_context(live, pipeline, context)
        old_session.deliver(_resumption_message("handle-1"))
        await old_session.handled()

        context.set_tools(_tools("book_table"))
        await pipeline.worker.queue_frame(LLMSetToolsFrame(tools=_tools("book_table")))
        await asyncio.wait_for(old_session.update_started.wait(), timeout=5)

        # The connection drops and resumes while old_session's send is still in flight.
        old_session.deliver(connection_dropped())
        await asyncio.sleep(0.05)
        release.set()
        await live.connected(attempts=2)
        await wait_until(
            lambda: bool(new_session.context_updates()),
            "new session to receive the context update after old send finished",
        )

    assert len(old_session.context_updates()) == 1
    (update,) = new_session.context_updates()
    assert _declared_names(update["tools"]) == ["book_table"]


@pytest.mark.asyncio
async def test_a_failed_send_on_a_replaced_session_is_not_an_error():
    release = asyncio.Event()
    old_session = ScriptedContextUpdateSession(
        block_until=release,
        fail_after_unblock=connection_closed(),
    )
    new_session = FakeLiveSession()
    live = FakeLiveAPI(script=lambda attempt: old_session if attempt == 1 else new_session)
    service = _service(live, system_instruction="Be brief.", tools=_tools("get_weather"))
    context = LLMContext(messages=[{"role": "user", "content": "hi"}])
    pipeline = LivePipeline(service)
    async with pipeline.running():
        await _start_with_context(live, pipeline, context)
        old_session.deliver(_resumption_message("handle-1"))
        await old_session.handled()

        context.set_tools(_tools("book_table"))
        await pipeline.worker.queue_frame(LLMSetToolsFrame(tools=_tools("book_table")))
        await asyncio.wait_for(old_session.update_started.wait(), timeout=5)

        # Drop the connection, wait for disconnect to begin, then unblock the
        # stale send so it fails against the replaced session.
        old_session.deliver(connection_dropped())
        await asyncio.wait_for(old_session.closed.wait(), timeout=5)
        release.set()
        await live.connected(attempts=2)
        await wait_until(
            lambda: bool(new_session.context_updates()),
            "new session to receive the context update",
        )
        await pipeline.send()

    assert pipeline.upstream.count(ErrorFrame) == 0
    (update,) = new_session.context_updates()
    assert _declared_names(update["tools"]) == ["book_table"]
