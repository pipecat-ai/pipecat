#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for model capability detection and interaction-status turn gating.

Models that perform background reasoning report an ``interaction_status`` on
``server_content``: ``turn_complete`` only closes an output chunk, while the
status says whether the server is still working. These tests run the service
against a fake Live session, deliver server messages through it, and assert
on the frames the service pushes downstream and the config it connects with.
"""

import asyncio
import contextlib
import io
import re
from collections.abc import AsyncIterator, Iterator
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from google.genai.types import (
    LiveConnectConfig,
    LiveServerContent,
    LiveServerMessage,
    Transcription,
)
from loguru import logger

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import (
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMUpdateSettingsFrame,
    TTSStoppedFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMAssistantAggregator
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.services.google.gemini_live import llm as llm_module
from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService
from tests.gemini_live_helpers import (
    BOT_AUDIO,
    FakeLiveAPI,
    FakeLiveSession,
    LivePipeline,
    connection_dropped,
    shortened_sleeps,
    wait_until,
)

THINKING_MODEL = "models/gemini-3.8-live-extended-thinking"

# The held-turn watchdog's timeout.
DEFERRED_TURN_COMPLETE_TIMEOUT_SECS = 30.0

# The frames that end a bot turn.
TURN_END_FRAMES = (TTSStoppedFrame, LLMFullResponseEndFrame)

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _message(
    *, turn_complete: bool = False, status: str | None = None, transcript: str | None = None
) -> LiveServerMessage:
    """A server message with the given turn_complete, interaction_status and transcript."""
    return LiveServerMessage(
        server_content=LiveServerContent(
            turn_complete=turn_complete or None,
            interaction_status=status,  # pyright: ignore[reportArgumentType]
            output_transcription=Transcription(text=transcript) if transcript else None,
        )
    )


def _service(live: FakeLiveAPI, model: str = THINKING_MODEL, **settings) -> GeminiLiveLLMService:
    return live.service(settings=GeminiLiveLLMService.Settings(model=model, **settings))


@contextlib.asynccontextmanager
async def _running(
    model: str = THINKING_MODEL, processors: list[FrameProcessor] | None = None
) -> AsyncIterator[tuple[LivePipeline, FakeLiveSession]]:
    """Run a connected service, with no frames recorded yet."""
    live = FakeLiveAPI()
    pipeline = LivePipeline(_service(live, model), processors)
    async with pipeline.running():
        await live.connected()
        await pipeline.send()
        pipeline.downstream.frames.clear()
        yield pipeline, live.session


async def _deliver(pipeline: LivePipeline, session: FakeLiveSession, *messages: LiveServerMessage):
    """Deliver server messages and wait for the frames they make to come out."""
    session.deliver(*messages)
    await session.handled()
    await pipeline.send()


async def _start_bot_turn(pipeline: LivePipeline, session: FakeLiveSession):
    """Have the server start a bot reply, and forget the frames that started it."""
    await _deliver(pipeline, session, BOT_AUDIO)
    pipeline.downstream.frames.clear()


def _frame_types(pipeline: LivePipeline) -> list[type]:
    return [type(f) for f in pipeline.downstream.frames]


def _turn_end_types(pipeline: LivePipeline) -> list[type]:
    return [t for t in _frame_types(pipeline) if t in TURN_END_FRAMES]


async def _connect_config(model: str, **settings) -> LiveConnectConfig:
    """The config a service connects with."""
    live = FakeLiveAPI()
    async with LivePipeline(_service(live, model, **settings)).running():
        await live.connected()
    return live.configs[0]


@contextlib.contextmanager
def _warnings() -> Iterator[io.StringIO]:
    """Collect the warnings logged inside the block."""
    sink = io.StringIO()
    handler_id = logger.add(sink, level="WARNING", format="{message}")
    try:
        yield sink
    finally:
        logger.remove(handler_id)


async def _reconnect(live: FakeLiveAPI, times: int):
    """Drop the connection ``times`` times, waiting for each reconnect."""
    for _ in range(times):
        live.session.deliver(connection_dropped())
        await live.connected(attempts=live.attempts + 1)


# ---------------------------------------------------------------------------
# Model capability detection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model, expected",
    [
        ("models/gemini-2.5-flash-native-audio-preview-12-2025", True),
        ("models/gemini-3-pro-preview", False),
        ("models/gemini-3.8-live", True),
        ("models/gemini-3.8-live-extended-thinking", True),
        ("models/gemini-4-live", True),
        ("models/gemini-2.0-flash-live-001", True),
    ],
)
def test_non_blocking_tool_support_by_model(model, expected):
    """Gemini 3.x models before 3.8 lack NON_BLOCKING; everything else has it.

    Intermediate function call results need NON_BLOCKING calls, so the service
    accepts them exactly where the model supports NON_BLOCKING.
    """
    service = _service(FakeLiveAPI(), model)
    assert service.accepts_intermediate_function_call_results is expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model, expected",
    [
        ("models/gemini-2.0-flash-live-001", False),
        ("models/gemini-2.5-flash-native-audio-preview-12-2025", False),
        # Vertex AI puts a dotted version after "gemini-live-".
        ("gemini-live-2.5-flash-native-audio", False),
        ("models/gemini-3-pro-preview", True),
        ("models/gemini-3.8-live", True),
        ("models/gemini-3.8-live-extended-thinking", True),
        ("models/gemini-4-live", True),
        # Gemini Live 1 is numbered apart from Gemini versions.
        ("models/gemini-live-1", True),
        # A number outside the version position isn't a version.
        ("tunedModels/gemini-voice-agent-2", True),
    ],
)
async def test_gemini_3_protocol_detection(model, expected):
    """Only Gemini 2.x uses the older protocol; every later model, Gemini Live 1 included, the 3.x one.

    The 3.x protocol only runs inference over a seeded context after a
    realtime input, so the service follows the seed with one.
    """
    async with _running(model) as (pipeline, session):
        await pipeline.send(
            LLMContextFrame(context=LLMContext(messages=[{"role": "user", "content": "Hello"}]))
        )
        await wait_until(lambda: session.client_contents(), "the seeded context")
        await pipeline.send()

    assert session.realtime_inputs() == ([{"text": " "}] if expected else [])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model, expected_level",
    [
        # Live thinking models require a thinking_level; an unset one defaults.
        ("models/gemini-3.8-live-extended-thinking", "LOW"),
        ("models/gemini-3.8-live", None),
        ("models/gemini-2.0-flash-live-001", None),
        ("models/gemini-2.5-flash-exp-native-audio-thinking-dialog", None),
    ],
)
async def test_thinking_level_defaults_only_on_live_thinking_models(model, expected_level):
    """Models that require a thinking_level get one; other models get no config."""
    thinking = (await _connect_config(model)).thinking_config

    if expected_level is None:
        assert thinking is None
    else:
        assert thinking is not None
        assert thinking.thinking_level == expected_level


@pytest.mark.asyncio
async def test_explicit_thinking_level_is_kept():
    """A configured thinking_level is never overridden by the default."""
    config = await _connect_config(THINKING_MODEL, thinking={"thinking_level": "HIGH"})

    assert config.thinking_config is not None
    assert config.thinking_config.thinking_level == "HIGH"


@pytest.mark.asyncio
async def test_thinking_level_default_merges_with_other_thinking_settings():
    """Defaulting the level keeps the rest of the config and leaves settings untouched."""
    live = FakeLiveAPI()
    service = _service(live, thinking={"include_thoughts": True})
    async with LivePipeline(service).running():
        await live.connected()

    thinking = live.configs[0].thinking_config
    assert thinking is not None
    assert thinking.include_thoughts is True
    assert thinking.thinking_level == "LOW"
    assert isinstance(service.settings, GeminiLiveLLMService.Settings)
    assert service.settings.thinking == {"include_thoughts": True}


# ---------------------------------------------------------------------------
# interaction_status gating
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_turn_complete_while_in_progress_holds_end_of_turn():
    """IN_PROGRESS means background work continues, so the bot turn stays open."""
    async with _running() as (pipeline, session):
        await _start_bot_turn(pipeline, session)

        await _deliver(pipeline, session, _message(turn_complete=True, status="IN_PROGRESS"))

        assert _frame_types(pipeline) == [], "end-of-turn frames must wait for an idle status"


@pytest.mark.asyncio
@pytest.mark.parametrize("idle_status", ["IDLE", "REQUIRES_ACTION"])
async def test_idle_status_closes_a_held_turn(idle_status):
    """Either spelling of the idle status releases the held end-of-turn frames."""
    async with _running() as (pipeline, session):
        await _start_bot_turn(pipeline, session)

        await _deliver(pipeline, session, _message(turn_complete=True, status="IN_PROGRESS"))
        assert _frame_types(pipeline) == []

        await _deliver(pipeline, session, _message(status=idle_status))

        assert _frame_types(pipeline) == [TTSStoppedFrame, LLMFullResponseEndFrame]


@pytest.mark.asyncio
async def test_turn_complete_bundled_with_idle_closes_immediately():
    """A turn_complete that already reports idle needs no deferral."""
    async with _running() as (pipeline, session):
        await _start_bot_turn(pipeline, session)

        await _deliver(pipeline, session, _message(turn_complete=True, status="IDLE"))

        assert _frame_types(pipeline) == [TTSStoppedFrame, LLMFullResponseEndFrame]


@pytest.mark.asyncio
async def test_turn_complete_without_interaction_status_closes_turn():
    """Models that never report a status keep the plain turn_complete behavior."""
    async with _running("models/gemini-2.5-flash-native-audio-preview-12-2025") as (
        pipeline,
        session,
    ):
        await _start_bot_turn(pipeline, session)

        await _deliver(pipeline, session, _message(turn_complete=True))

        assert _frame_types(pipeline) == [TTSStoppedFrame, LLMFullResponseEndFrame]


@pytest.mark.asyncio
async def test_unspecified_status_does_not_hold_the_turn():
    """An UNSPECIFIED status carries no information and must not defer the turn."""
    async with _running() as (pipeline, session):
        await _start_bot_turn(pipeline, session)

        await _deliver(
            pipeline, session, _message(turn_complete=True, status="INTERACTION_STATUS_UNSPECIFIED")
        )

        assert _frame_types(pipeline) == [TTSStoppedFrame, LLMFullResponseEndFrame]


@pytest.mark.asyncio
async def test_idle_without_a_held_turn_pushes_nothing():
    """An idle status outside a deferred turn is a no-op."""
    async with _running() as (pipeline, session):
        await _deliver(pipeline, session, _message(status="IDLE"))

        assert _frame_types(pipeline) == []


@pytest.mark.asyncio
async def test_interruption_discards_a_held_turn():
    """After a barge-in the held turn is dropped, so a later idle doesn't close the next reply."""
    async with _running() as (pipeline, session):
        await _start_bot_turn(pipeline, session)

        await _deliver(pipeline, session, _message(turn_complete=True, status="IN_PROGRESS"))
        await pipeline.send(InterruptionFrame())
        await _start_bot_turn(pipeline, session)

        await _deliver(pipeline, session, _message(status="IDLE"))

        assert _frame_types(pipeline) == [], "an interrupted turn must not be closed later"


@pytest.mark.asyncio
async def test_held_turn_is_released_when_idle_never_arrives():
    """The watchdog closes the turn if the server never reports going idle."""
    with shortened_sleeps(DEFERRED_TURN_COMPLETE_TIMEOUT_SECS, to=0.05):
        async with _running() as (pipeline, session):
            await _start_bot_turn(pipeline, session)

            await _deliver(pipeline, session, _message(turn_complete=True, status="IN_PROGRESS"))
            assert _frame_types(pipeline) == []

            await wait_until(lambda: _frame_types(pipeline), "the watchdog to close the turn")

            assert _frame_types(pipeline) == [TTSStoppedFrame, LLMFullResponseEndFrame]


@pytest.mark.asyncio
async def test_streaming_content_keeps_held_turn_open():
    """Server messages restart the watchdog, so a reply still streaming past
    the timeout window is not forced closed; the watchdog fires only once the
    server actually goes silent."""
    with shortened_sleeps(DEFERRED_TURN_COMPLETE_TIMEOUT_SECS, to=0.1):
        async with _running() as (pipeline, session):
            await _start_bot_turn(pipeline, session)

            await _deliver(pipeline, session, _message(turn_complete=True, status="IN_PROGRESS"))
            # Stream transcription chunks across several timeout windows.
            for _ in range(5):
                await asyncio.sleep(0.05)
                await _deliver(pipeline, session, _message(transcript="still talking "))

            assert LLMFullResponseEndFrame not in _frame_types(pipeline), (
                "a held turn must stay open while content is still streaming"
            )

            await wait_until(
                lambda: LLMFullResponseEndFrame in _frame_types(pipeline),
                "the watchdog to close the turn",
            )

            assert _frame_types(pipeline)[-2:] == [TTSStoppedFrame, LLMFullResponseEndFrame]


@pytest.mark.asyncio
@pytest.mark.parametrize("closing_status", ["REQUIRES_ACTION", "INTERACTION_STATUS_UNSPECIFIED"])
async def test_closing_turn_complete_supersedes_a_held_turn(closing_status):
    """A held turn is superseded, not closed twice, by a turn_complete that ends the turn."""
    async with _running() as (pipeline, session):
        await _start_bot_turn(pipeline, session)

        await _deliver(pipeline, session, _message(turn_complete=True, status="IN_PROGRESS"))
        await _deliver(pipeline, session, _message(turn_complete=True, status=closing_status))

        assert _frame_types(pipeline) == [TTSStoppedFrame, LLMFullResponseEndFrame]

        # Nothing is held any more, so an idle status during the next reply
        # leaves that reply open.
        await _start_bot_turn(pipeline, session)
        await _deliver(pipeline, session, _message(status="IDLE"))

        assert _turn_end_types(pipeline) == [], "the superseded turn was closed again"


# ---------------------------------------------------------------------------
# Unsupported-SDK warning
# ---------------------------------------------------------------------------


async def _warnings_while(
    model: str, *, sdk_has_field: bool, monkeypatch, connects: int = 1
) -> str:
    """Connect ``connects`` times, returning whatever was logged at WARNING."""
    fields = {"interaction_status": object()} if sdk_has_field else {}
    monkeypatch.setattr(
        llm_module, "LiveServerContent", SimpleNamespace(model_fields=fields), raising=True
    )
    live = FakeLiveAPI()
    with _warnings() as sink:
        async with LivePipeline(_service(live, model)).running():
            await live.connected()
            await _reconnect(live, connects - 1)
    return sink.getvalue()


@pytest.mark.asyncio
async def test_warns_when_sdk_predates_interaction_status(monkeypatch):
    """A thinking model on an SDK without the field can't get the turn gating."""
    output = await _warnings_while(THINKING_MODEL, sdk_has_field=False, monkeypatch=monkeypatch)

    assert "google-genai" in output
    assert re.search(r"google-genai>=\d+\.\d+\.\d+", output), (
        "the warning must name the version that fixes it"
    )


@pytest.mark.asyncio
async def test_no_warning_when_sdk_supports_interaction_status(monkeypatch):
    """With a current SDK there is nothing to warn about."""
    output = await _warnings_while(THINKING_MODEL, sdk_has_field=True, monkeypatch=monkeypatch)

    assert "interaction_status" not in output


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    [
        "models/gemini-3.8-live",
        "models/gemini-2.5-flash-native-audio-preview-12-2025",
        "models/gemini-2.5-flash-exp-native-audio-thinking-dialog",
    ],
)
async def test_no_warning_for_models_that_report_no_status(model, monkeypatch):
    """Models that never report a status lose nothing on an older SDK."""
    output = await _warnings_while(model, sdk_has_field=False, monkeypatch=monkeypatch)

    assert "interaction_status" not in output


@pytest.mark.asyncio
async def test_sdk_warning_is_logged_once(monkeypatch):
    """Reconnects must not repeat the warning."""
    output = await _warnings_while(
        THINKING_MODEL, sdk_has_field=False, monkeypatch=monkeypatch, connects=3
    )

    assert output.count("Upgrade to google-genai") == 1


# ---------------------------------------------------------------------------
# Tool behavior declarations
# ---------------------------------------------------------------------------


def _tool_service(live: FakeLiveAPI, model: str, **settings) -> GeminiLiveLLMService:
    """A service with one sync and one async tool."""
    tools = ToolsSchema(
        standard_tools=[
            FunctionSchema(name=name, description=name, properties={}, required=[])
            for name in ("sync_tool", "async_tool")
        ]
    )
    service = live.service(
        settings=GeminiLiveLLMService.Settings(model=model, **settings), tools=tools
    )
    service.register_function("sync_tool", AsyncMock(), cancellable_by_llm=False)
    service.register_function("async_tool", AsyncMock(), cancel_on_interruption=False)
    return service


def _behaviors(config: LiveConnectConfig) -> dict[str, str | None]:
    """The behavior each function is declared with, by name."""
    assert config.tools
    tool = config.tools[0]
    assert isinstance(tool, dict)
    return {d["name"]: d.get("behavior") for d in tool["function_declarations"]}


async def _connect_tool_service(model: str, connects: int = 1) -> FakeLiveAPI:
    """Connect a service with tools ``connects`` times."""
    live = FakeLiveAPI()
    async with LivePipeline(_tool_service(live, model)).running():
        await live.connected()
        await _reconnect(live, connects - 1)
    return live


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model, sync_behavior",
    [
        # BLOCKING is already the default outside the 3.8 Live family.
        ("models/gemini-2.0-flash-live-001", None),
        # The 3.8 Live family defaults to NON_BLOCKING, so blocking is declared.
        ("models/gemini-3.8-live", "BLOCKING"),
        # Live thinking models accept only NON_BLOCKING.
        ("models/gemini-3.8-live-extended-thinking", None),
    ],
)
async def test_sync_tools_block_where_the_model_allows_it(model, sync_behavior):
    """Synchronous tools keep blocking semantics wherever the model can honor them."""
    live = await _connect_tool_service(model)

    behaviors = _behaviors(live.configs[0])

    assert behaviors["sync_tool"] == sync_behavior
    assert behaviors["async_tool"] == "NON_BLOCKING"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model, thinking, sync_behavior",
    [
        ("models/gemini-live-1", {}, "BLOCKING"),
        ("gemini-live-1", {}, "BLOCKING"),
        ("models/gemini-live-1", {"thinking_level": "MINIMAL"}, "BLOCKING"),
        ("models/gemini-live-1", {"thinking_level": "LOW"}, None),
        ("models/gemini-live-1", {"thinking_level": "MEDIUM"}, None),
        ("models/gemini-live-1", {"thinking_level": "HIGH"}, None),
        ("models/gemini-4-live", {}, "BLOCKING"),
        ("gemini-live-2.5-flash-native-audio", {}, None),
        ("tunedModels/gemini-voice-agent-2", {}, None),
    ],
)
async def test_gemini_live_1_sync_tool_behavior(model, thinking, sync_behavior):
    """Only explicitly documented models and thinking levels get BLOCKING declarations."""
    live = FakeLiveAPI()
    service = _tool_service(live, model, thinking=thinking)
    async with LivePipeline(service).running():
        await live.connected()

    behaviors = _behaviors(live.configs[0])
    assert behaviors["sync_tool"] == sync_behavior
    assert behaviors["async_tool"] == "NON_BLOCKING"


@pytest.mark.asyncio
@pytest.mark.parametrize("higher_level", ["LOW", "MEDIUM", "HIGH"])
async def test_gemini_live_1_raw_tools_after_thinking_level_update(higher_level):
    """Reconnects must rederive behavior from the original user-supplied declarations."""
    tools = [
        {
            "function_declarations": [
                {"name": "sync_tool", "description": "look up an item"},
                {"name": "async_tool", "description": "run in the background"},
            ]
        }
    ]
    live = FakeLiveAPI()
    service = live.service(
        settings=GeminiLiveLLMService.Settings(model="models/gemini-live-1"),
        tools=tools,
    )
    service.register_function("sync_tool", AsyncMock(), cancellable_by_llm=False)
    service.register_function("async_tool", AsyncMock(), cancel_on_interruption=False)

    async with LivePipeline(service).running() as pipeline:
        await live.connected()
        assert _behaviors(live.configs[0]) == {
            "sync_tool": "BLOCKING",
            "async_tool": "NON_BLOCKING",
        }

        await pipeline.send(
            LLMUpdateSettingsFrame(
                delta=GeminiLiveLLMService.Settings(thinking={"thinking_level": higher_level})
            )
        )
        await _reconnect(live, 1)
        assert live.configs[1].thinking_config.thinking_level == higher_level
        assert _behaviors(live.configs[1]) == {
            "sync_tool": None,
            "async_tool": "NON_BLOCKING",
        }

        await pipeline.send(
            LLMUpdateSettingsFrame(
                delta=GeminiLiveLLMService.Settings(thinking={"thinking_level": "MINIMAL"})
            )
        )
        await _reconnect(live, 1)
        assert _behaviors(live.configs[2]) == {
            "sync_tool": "BLOCKING",
            "async_tool": "NON_BLOCKING",
        }

    assert _behaviors(live.configs[1])["sync_tool"] is None
    assert all("behavior" not in decl for decl in tools[0]["function_declarations"])


@pytest.mark.asyncio
@pytest.mark.parametrize("higher_level", ["LOW", "MEDIUM", "HIGH"])
async def test_gemini_live_1_explicit_blocking_raw_tools_at_higher_thinking(higher_level):
    """Never send a BLOCKING override to a model that cannot accept it."""
    tools = [
        {
            "function_declarations": [
                {"name": "first", "behavior": "BLOCKING"},
                {"name": "second", "behavior": "BLOCKING"},
                {"name": "third", "behavior": "NON_BLOCKING"},
            ]
        }
    ]
    live = FakeLiveAPI()
    service = live.service(
        settings=GeminiLiveLLMService.Settings(
            model="models/gemini-live-1", thinking={"thinking_level": higher_level}
        ),
        tools=tools,
    )
    for name in ("first", "second", "third"):
        service.register_function(name, AsyncMock(), cancellable_by_llm=False)

    with _warnings() as sink:
        async with LivePipeline(service).running():
            await live.connected()
            await _reconnect(live, 1)

    expected = {"first": None, "second": None, "third": "NON_BLOCKING"}
    assert all(_behaviors(config) == expected for config in live.configs)
    assert sink.getvalue().count("won't pause") == 1
    assert [d["behavior"] for d in tools[0]["function_declarations"]] == [
        "BLOCKING",
        "BLOCKING",
        "NON_BLOCKING",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("thinking", [{}, {"thinking_level": "MINIMAL"}])
async def test_gemini_live_1_keeps_explicit_non_blocking_raw_tools(thinking):
    """A blocking default must not override an explicitly nonblocking native tool."""
    tools = [
        {
            "function_declarations": [
                {"name": "explicit_non_blocking", "behavior": "NON_BLOCKING"},
                {"name": "default_sync"},
                {"name": "explicit_blocking", "behavior": "BLOCKING"},
                {"name": "registered_async", "behavior": "BLOCKING"},
            ]
        }
    ]
    live = FakeLiveAPI()
    service = live.service(
        settings=GeminiLiveLLMService.Settings(model="models/gemini-live-1", thinking=thinking),
        tools=tools,
    )
    for name in ("explicit_non_blocking", "default_sync", "explicit_blocking"):
        service.register_function(name, AsyncMock(), cancellable_by_llm=False)
    service.register_function("registered_async", AsyncMock(), cancel_on_interruption=False)

    async with LivePipeline(service).running():
        await live.connected()
        await _reconnect(live, 1)

    expected = {
        "explicit_non_blocking": "NON_BLOCKING",
        "default_sync": "BLOCKING",
        "explicit_blocking": "BLOCKING",
        "registered_async": "NON_BLOCKING",
    }
    assert all(_behaviors(config) == expected for config in live.configs)
    assert [d.get("behavior") for d in tools[0]["function_declarations"]] == [
        "NON_BLOCKING",
        None,
        "BLOCKING",
        "BLOCKING",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "initial_level, next_level, initial_behavior, next_behavior",
    [
        (None, "HIGH", "BLOCKING", None),
        ("MINIMAL", "LOW", "BLOCKING", None),
        ("HIGH", "MINIMAL", None, "BLOCKING"),
    ],
)
async def test_gemini_live_1_thinking_update_during_reconnect(
    initial_level, next_level, initial_behavior, next_behavior, monkeypatch
):
    """One handshake uses one thinking snapshot even if file preparation yields."""
    thinking = {"thinking_level": initial_level} if initial_level else {}
    live = FakeLiveAPI()
    service = _tool_service(live, "models/gemini-live-1", thinking=thinking)
    async with LivePipeline(service).running() as pipeline:
        await live.connected()
        await pipeline.send(
            LLMContextFrame(context=LLMContext(messages=[{"role": "user", "content": "Hello"}]))
        )
        await wait_until(lambda: live.session.client_contents(), "context to be seeded")

        # Pause only the asynchronous file preparation within the real adapter.
        # A settings update can be consumed by the frame processor while the
        # reconnect task waits for this I/O.
        adapter = service.get_llm_adapter()
        original_prepare = adapter.prepare_file_content
        entered = asyncio.Event()
        resume = asyncio.Event()

        async def paused_prepare(context):
            entered.set()
            await resume.wait()
            await original_prepare(context)

        monkeypatch.setattr(adapter, "prepare_file_content", paused_prepare)
        live.session.deliver(connection_dropped())
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            await pipeline.send(
                LLMUpdateSettingsFrame(
                    delta=GeminiLiveLLMService.Settings(thinking={"thinking_level": next_level})
                )
            )
        finally:
            resume.set()

        await live.connected(attempts=2)
        config = live.configs[1]
        assert (config.thinking_config.thinking_level if config.thinking_config else None) == (
            initial_level
        )
        assert _behaviors(config)["sync_tool"] == initial_behavior
        assert _behaviors(config)["async_tool"] == "NON_BLOCKING"

        # The subsequent connection uses the updated level and matching tags.
        await _reconnect(live, 1)
        config = live.configs[2]
        assert config.thinking_config.thinking_level == next_level
        assert _behaviors(config)["sync_tool"] == next_behavior
        assert _behaviors(config)["async_tool"] == "NON_BLOCKING"


@pytest.mark.asyncio
async def test_sync_tool_on_a_strictly_non_blocking_model_warns_once():
    """Synchronous tools can't block on live thinking models; say so once."""
    with _warnings() as sink:
        await _connect_tool_service(THINKING_MODEL, connects=2)

    assert sink.getvalue().count("won't pause") == 1


@pytest.mark.asyncio
async def test_no_warning_when_sync_tools_can_block():
    """On gemini-3.8-live the BLOCKING declaration restores sync semantics silently."""
    with _warnings() as sink:
        await _connect_tool_service("models/gemini-3.8-live")

    assert "won't pause" not in sink.getvalue()


# ---------------------------------------------------------------------------
# Context recording across an interruption
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_partial_assistant_message_survives_interruption():
    """Text streamed before a barge-in reaches the context even though the
    turn-closing frames are still held waiting for an idle status."""
    # Stream a reply that is cut short into an assistant aggregator:
    # transcription chunks arrive, turn_complete is held because the status is
    # IN_PROGRESS, then the user barges in.
    context = LLMContext()
    aggregator = LLMAssistantAggregator(context)
    async with _running(processors=[aggregator]) as (pipeline, session):
        await _deliver(
            pipeline, session, _message(transcript="The answer "), _message(transcript="is 42.")
        )
        await _deliver(pipeline, session, _message(turn_complete=True, status="IN_PROGRESS"))
        await pipeline.send(InterruptionFrame())

    assistant_messages = [
        m for m in context.get_messages() if isinstance(m, dict) and m.get("role") == "assistant"
    ]
    assert assistant_messages, "the partial reply must be recorded on interruption"
    assert assistant_messages[-1]["content"] == "The answer is 42."
