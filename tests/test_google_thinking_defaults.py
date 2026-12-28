#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the lowest-thinking defaults in GoogleLLMService."""

import io
from collections.abc import Callable
from typing import Any

import pytest
from google.genai.types import GenerateContentConfig, ThinkingConfig, ThinkingLevel
from loguru import logger

from pipecat.frames.frames import LLMContextFrame, LLMUpdateSettingsFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.google.llm import GoogleLLMService
from pipecat.services.google.vertex.llm import GoogleVertexLLMService
from pipecat.tests.utils import run_test
from tests.google_llm_helpers import FakeGenaiModels, google_llm_service, google_vertex_llm_service


async def _sent_config(service: GoogleLLMService, models: FakeGenaiModels) -> GenerateContentConfig:
    """The generation config a one-shot request from the service carries."""
    await service.run_inference(LLMContext())
    return models.requests[-1]["config"]


async def _applied_thinking_config(model: str) -> ThinkingConfig | None:
    """Return the thinking config the service sends for a model, if any."""
    models = FakeGenaiModels()
    service = google_llm_service(models, settings=GoogleLLMService.Settings(model=model))

    config = await _sent_config(service, models)

    return config.thinking_config


def _warnings_from(build: Callable[[], Any]) -> str:
    """Return the WARNING-level log output produced while calling build."""
    sink = io.StringIO()
    handler_id = logger.add(sink, level="WARNING", format="{message}")
    try:
        build()
    finally:
        logger.remove(handler_id)
    return sink.getvalue()


async def _log_lines(*models: str) -> list[str]:
    """Return what two requests log, at INFO and above, for each model in turn.

    The line each model switch logs is left out.
    """
    service = google_llm_service(settings=GoogleLLMService.Settings(model=models[0]))
    frames = []
    for model in models:
        frames.append(LLMUpdateSettingsFrame(delta=GoogleLLMService.Settings(model=model)))
        frames += [LLMContextFrame(LLMContext()), LLMContextFrame(LLMContext())]
    sink = io.StringIO()
    handler_id = logger.add(
        sink,
        level="INFO",
        format="{level} {message}",
        filter=lambda record: "updated settings" not in record["message"],
    )
    try:
        await run_test(service, frames_to_send=frames)
    finally:
        logger.remove(handler_id)
    return sink.getvalue().splitlines()


# --- default thinking config per model --------------------------------------


@pytest.mark.asyncio
async def test_gemini_25_flash_lite_disables_thinking_with_a_budget():
    """2.5 Flash-Lite takes a budget, and zero turns thinking off."""
    assert await _applied_thinking_config("gemini-2.5-flash-lite") == ThinkingConfig(
        thinking_budget=0
    )


@pytest.mark.asyncio
async def test_rerouted_gemini_25_models_use_their_successors_level():
    """gemini-2.5-flash and -pro are served by Gemini 3 models, which take a level."""
    assert await _applied_thinking_config("gemini-2.5-flash") == ThinkingConfig(
        thinking_level="minimal"
    )
    assert await _applied_thinking_config("gemini-2.5-pro") == ThinkingConfig(thinking_level="low")


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["gemini-3.6-flash", "gemini-3.5-flash-lite", "gemma-4-31b-it"])
async def test_models_that_accept_it_use_the_minimal_level(model):
    """Gemini 3 and Gemma 4 models take a level, and minimal is the lowest."""
    assert await _applied_thinking_config(model) == ThinkingConfig(thinking_level="minimal")


@pytest.mark.asyncio
async def test_gemini_31_pro_uses_the_lowest_level_it_accepts():
    """3.1 Pro doesn't support minimal, so it gets low instead."""
    assert await _applied_thinking_config("gemini-3.1-pro-preview") == ThinkingConfig(
        thinking_level="low"
    )


@pytest.mark.asyncio
async def test_gemini_37_flash_uses_the_lowest_level_it_accepts():
    """3.7 Flash rejects minimal outright, so it gets low instead."""
    assert await _applied_thinking_config("gemini-3.7-flash") == ThinkingConfig(
        thinking_level="low"
    )


@pytest.mark.asyncio
async def test_gemini_38_flash_uses_the_lowest_level_it_accepts():
    """3.8 Flash rejects minimal outright, so it gets low instead."""
    assert await _applied_thinking_config("gemini-3.8-flash") == ThinkingConfig(
        thinking_level="low"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model", ["gemini-4-argon", "gemini-4-carbon", "gemini-4-hydrogen", "gemini-4-neon"]
)
async def test_gemini_4_models_use_the_lowest_level_they_accept(model):
    """Gemini 4 models reject minimal outright, so they get low instead."""
    assert await _applied_thinking_config(model) == ThinkingConfig(thinking_level="low")


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["gemini-helium", "gemini-4-helium"])
async def test_helium_uses_the_minimal_level(model):
    """Helium accepts minimal, where the other Gemini 4 models stop at low."""
    assert await _applied_thinking_config(model) == ThinkingConfig(thinking_level="minimal")


@pytest.mark.asyncio
async def test_every_id_form_of_a_listed_model_is_recognized():
    """Resource paths and version suffixes name the same model."""
    assert await _applied_thinking_config("models/gemini-3.6-flash") == ThinkingConfig(
        thinking_level="minimal"
    )
    assert await _applied_thinking_config(
        "publishers/google/models/gemini-3.6-flash"
    ) == ThinkingConfig(thinking_level="minimal")
    assert await _applied_thinking_config("gemini-2.5-flash-lite-001") == ThinkingConfig(
        thinking_budget=0
    )


@pytest.mark.asyncio
async def test_unlisted_models_run_at_googles_default():
    """Only listed models get a thinking default, so a new model is never guessed at."""
    for model in ("gemini-3.9-flash", "gemini-flash-latest", "gemini-3.1-flash-image"):
        assert await _applied_thinking_config(model) is None, model


@pytest.mark.asyncio
async def test_thinking_config_in_extra_is_left_alone():
    """A thinking config passed through extra wins too."""
    models = FakeGenaiModels()
    service = google_llm_service(
        models,
        settings=GoogleLLMService.Settings(
            model="gemini-3.6-flash", extra={"thinking_config": {"thinking_level": "high"}}
        ),
    )

    config = await _sent_config(service, models)

    assert config.thinking_config == ThinkingConfig(thinking_level="high")


@pytest.mark.asyncio
async def test_the_applied_default_is_logged_once_per_model():
    """The developer learns what Pipecat sent, and when to change it, once per model."""
    lines = await _log_lines("gemini-3.6-flash", "gemini-3.8-flash")

    assert len(lines) == 2
    assert all(line.startswith("INFO") for line in lines)
    assert "thinking_config={'thinking_level': 'minimal'} to gemini-3.6-flash," in lines[0]
    assert "multistep reasoning" in lines[0]
    assert "set `thinking` in GoogleLLMService.Settings" in lines[0]
    assert "to gemini-3.8-flash," in lines[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["gemini-3.9-flash", "gemini-flash-latest", "gemma-4-e4b-it"])
async def test_an_unlisted_model_that_can_think_is_warned_about_once(model):
    """A model without a default may think before replying, so the developer hears."""
    lines = await _log_lines(model)

    assert len(lines) == 1
    assert lines[0].startswith("WARNING")
    assert f"no thinking default for {model}" in lines[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["gemini-2.0-flash", "gemini-3.1-flash-image"])
async def test_nothing_is_logged_for_a_model_that_cant_think(model):
    """Models without thinking have no latency to recover."""
    assert await _log_lines(model) == []


@pytest.mark.asyncio
async def test_nothing_is_logged_when_thinking_is_configured():
    """An explicit setting is the developer's choice, and needs no comment."""
    service = google_llm_service(
        settings=GoogleLLMService.Settings(
            model="gemini-3.9-flash", thinking=GoogleLLMService.ThinkingConfig(thinking_level="low")
        ),
    )
    sink = io.StringIO()
    handler_id = logger.add(sink, level="INFO", format="{message}")
    try:
        await service.run_inference(LLMContext())
    finally:
        logger.remove(handler_id)

    assert sink.getvalue() == ""


@pytest.mark.asyncio
async def test_a_configured_thinking_config_is_left_alone():
    """An explicit thinking config wins over the low-latency default."""
    models = FakeGenaiModels()
    service = google_llm_service(
        models,
        settings=GoogleLLMService.Settings(
            model="gemini-3.7-flash",
            thinking=GoogleLLMService.ThinkingConfig(thinking_level="high"),
        ),
    )

    config = await _sent_config(service, models)

    assert config.thinking_config == ThinkingConfig(thinking_level="high")


# --- every inference path ----------------------------------------------------


@pytest.mark.asyncio
async def test_run_inference_applies_the_thinking_default():
    """Out-of-band inference gets the same default as the in-pipeline path."""
    models = FakeGenaiModels()
    service = google_llm_service(
        models,
        settings=GoogleLLMService.Settings(
            model="gemini-3.6-flash", system_instruction="You are helpful."
        ),
    )

    await service.run_inference(LLMContext(messages=[{"role": "user", "content": "hi"}]))

    config = models.requests[-1]["config"]
    assert config.thinking_config.thinking_level == ThinkingLevel.MINIMAL


@pytest.mark.asyncio
async def test_streamed_inference_applies_the_thinking_default():
    """The in-pipeline path sends the default too."""
    models = FakeGenaiModels()
    service = google_llm_service(
        models, settings=GoogleLLMService.Settings(model="gemini-3.6-flash")
    )

    await run_test(service, frames_to_send=[LLMContextFrame(LLMContext())])

    config = models.requests[-1]["config"]
    assert config.thinking_config.thinking_level == ThinkingLevel.MINIMAL


# --- warning on a budget that may not control thinking ----------------------


def test_thinking_budget_on_a_gemini_3_model_warns():
    """Gemini 3 takes a level, so a budget set on one may not apply."""
    output = _warnings_from(
        lambda: GoogleLLMService(
            api_key="test-key",
            settings=GoogleLLMService.Settings(
                model="gemini-3.6-flash",
                thinking=GoogleLLMService.ThinkingConfig(thinking_budget=0),
            ),
        )
    )

    assert "thinking_budget" in output
    assert "gemini-3.6-flash" in output
    assert "thinking_level" in output


def test_thinking_budget_on_a_gemma_4_model_warns():
    """Gemma 4 takes a level too."""
    output = _warnings_from(
        lambda: GoogleLLMService(
            api_key="test-key",
            settings=GoogleLLMService.Settings(
                model="models/gemma-4-31b-it",
                thinking=GoogleLLMService.ThinkingConfig(thinking_budget=0),
            ),
        )
    )

    assert "thinking_budget" in output


def test_thinking_budget_on_a_gemini_4_model_warns():
    """Gemini 4 takes a level, and rejects a budget."""
    output = _warnings_from(
        lambda: GoogleLLMService(
            api_key="test-key",
            settings=GoogleLLMService.Settings(
                model="gemini-4-argon",
                thinking=GoogleLLMService.ThinkingConfig(thinking_budget=0),
            ),
        )
    )

    assert "thinking_budget" in output


def test_thinking_budget_on_helium_warns():
    """Helium takes a level, under a name that carries no family prefix."""
    output = _warnings_from(
        lambda: GoogleLLMService(
            api_key="test-key",
            settings=GoogleLLMService.Settings(
                model="gemini-helium",
                thinking=GoogleLLMService.ThinkingConfig(thinking_budget=0),
            ),
        )
    )

    assert "thinking_budget" in output


@pytest.mark.parametrize("model", ["gemini-2.5-flash", "gemini-2.5-pro"])
def test_thinking_budget_on_a_rerouted_gemini_25_model_warns(model):
    """gemini-2.5-flash and -pro are served by Gemini 3 models, which take a level."""
    output = _warnings_from(
        lambda: GoogleLLMService(
            api_key="test-key",
            settings=GoogleLLMService.Settings(
                model=model,
                thinking=GoogleLLMService.ThinkingConfig(thinking_budget=0),
            ),
        )
    )

    assert "thinking_budget" in output


def test_thinking_budget_on_a_gemini_25_model_does_not_warn():
    """2.5 Flash-Lite honors a budget, so there is nothing to warn about."""
    output = _warnings_from(
        lambda: GoogleLLMService(
            api_key="test-key",
            settings=GoogleLLMService.Settings(
                model="gemini-2.5-flash-lite",
                thinking=GoogleLLMService.ThinkingConfig(thinking_budget=0),
            ),
        )
    )

    assert "thinking_budget" not in output


def test_thinking_level_on_a_gemini_3_model_does_not_warn():
    """A level is the right control for Gemini 3."""
    output = _warnings_from(
        lambda: GoogleLLMService(
            api_key="test-key",
            settings=GoogleLLMService.Settings(
                model="gemini-3.6-flash",
                thinking=GoogleLLMService.ThinkingConfig(thinking_level="low"),
            ),
        )
    )

    assert "thinking_budget" not in output


@pytest.mark.asyncio
async def test_switching_to_a_gemini_3_model_at_runtime_warns():
    """Changing the model re-checks the thinking configuration against it."""
    service = google_llm_service(
        settings=GoogleLLMService.Settings(
            model="gemini-2.5-flash-lite",
            thinking=GoogleLLMService.ThinkingConfig(thinking_budget=0),
        ),
    )

    sink = io.StringIO()
    handler_id = logger.add(sink, level="WARNING", format="{message}")
    try:
        await run_test(
            service,
            frames_to_send=[
                LLMUpdateSettingsFrame(delta=GoogleLLMService.Settings(model="gemini-3.6-flash"))
            ],
        )
    finally:
        logger.remove(handler_id)

    assert "thinking_budget" in sink.getvalue()


# --- Vertex defaults --------------------------------------------------


def test_vertex_defaults_to_gemini_3_on_the_global_endpoint():
    """Vertex serves the Gemini 3 series only from global, so both defaults pair."""
    service, client_class = google_vertex_llm_service()

    assert service.settings.model == "gemini-3.8-flash"
    assert client_class.call_args.kwargs["location"] == "global"


@pytest.mark.asyncio
async def test_vertex_shares_the_thinking_defaults():
    """The Vertex service picks its thinking default from the same per-model table."""
    models = FakeGenaiModels()
    service, _ = google_vertex_llm_service(
        models, settings=GoogleVertexLLMService.Settings(model="gemini-3.7-flash")
    )

    config = await _sent_config(service, models)

    assert config.thinking_config == ThinkingConfig(thinking_level="low")


def test_vertex_warns_on_a_thinking_budget_for_gemini_3():
    """The warning covers the Vertex service too."""
    output = _warnings_from(
        lambda: google_vertex_llm_service(
            settings=GoogleVertexLLMService.Settings(
                model="gemini-3.6-flash",
                thinking=GoogleVertexLLMService.ThinkingConfig(thinking_budget=0),
            )
        )
    )

    assert "thinking_budget" in output


# --- use_provider_thinking_default -------------------------------------------


@pytest.mark.asyncio
async def test_use_provider_thinking_default_runs_at_googles_default():
    """The setting sends no default and logs the reason at DEBUG."""
    models = FakeGenaiModels()
    service = google_llm_service(
        models,
        settings=GoogleLLMService.Settings(
            model="gemini-3.6-flash", use_provider_thinking_default=True
        ),
    )
    sink = io.StringIO()
    handler_id = logger.add(sink, level="DEBUG", format="{level} {message}")
    try:
        await service.run_inference(LLMContext())
        await service.run_inference(LLMContext())
    finally:
        logger.remove(handler_id)
    lines = sink.getvalue().splitlines()

    assert models.requests[0]["config"].thinking_config is None
    assert len(lines) == 1
    assert lines[0].startswith("DEBUG")
    assert "use_provider_thinking_default is set, so gemini-3.6-flash runs" in lines[0]
