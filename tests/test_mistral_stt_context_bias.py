#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for MistralSTTService context biasing."""

import asyncio
from types import SimpleNamespace

import pytest
from loguru import logger

stt_mod = pytest.importorskip("pipecat.services.mistral.stt", exc_type=ImportError)

from pipecat.tests.utils import run_test

BIAS_MODEL = "voxtral-mini-transcribe-realtime-3"


@pytest.fixture
def warnings():
    messages = []
    sink_id = logger.add(messages.append, level="WARNING")
    yield messages
    logger.remove(sink_id)


class FakeConnection:
    is_closed = False

    async def events(self):
        await asyncio.Event().wait()
        yield

    async def close(self):
        self.is_closed = True


async def _run(monkeypatch, connect, **settings):
    """Run the service against a Mistral client whose realtime connect is ``connect``."""

    def client(**kwargs):
        return SimpleNamespace(audio=SimpleNamespace(realtime=SimpleNamespace(connect=connect)))

    monkeypatch.setattr(stt_mod, "Mistral", client)
    service = stt_mod.MistralSTTService(
        api_key="test", settings=stt_mod.MistralSTTSettings(**settings)
    )
    await run_test(service, frames_to_send=[])


@pytest.mark.asyncio
async def test_context_bias_forwarded_when_sdk_and_model_support_it(monkeypatch):
    captured = {}

    async def connect(model, audio_format=None, target_streaming_delay_ms=None, context_bias=None):
        captured.update({"model": model, "context_bias": context_bias})
        return FakeConnection()

    await _run(monkeypatch, connect, model=BIAS_MODEL, context_bias=["Pipecat", "Voxtral"])

    assert captured["context_bias"] == ["Pipecat", "Voxtral"]
    assert captured["model"] == BIAS_MODEL


@pytest.mark.asyncio
async def test_context_bias_not_sent_to_unsupported_model(monkeypatch, warnings):
    captured = {}

    async def connect(model, audio_format=None, target_streaming_delay_ms=None, **kwargs):
        captured.update(kwargs)
        return FakeConnection()

    # The default 2602 model does not accept session-level context biasing.
    await _run(monkeypatch, connect, context_bias=["Pipecat"])

    assert "context_bias" not in captured
    assert any("does not support context biasing" in str(m) for m in warnings)


@pytest.mark.asyncio
async def test_context_bias_skipped_when_sdk_lacks_support(monkeypatch, warnings):
    captured = {}

    async def connect(model, audio_format=None, target_streaming_delay_ms=None):
        captured["model"] = model
        return FakeConnection()

    await _run(monkeypatch, connect, model=BIAS_MODEL, context_bias=["Pipecat"])

    assert captured["model"] == BIAS_MODEL
    assert any("mistralai>=3.6.0" in str(m) for m in warnings)
