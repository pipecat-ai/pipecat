#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for MistralSTTService context biasing."""

import asyncio
import types

import pytest
from loguru import logger

stt_mod = pytest.importorskip("pipecat.services.mistral.stt", exc_type=ImportError)

BIAS_MODEL = "voxtral-mini-transcribe-realtime-3"


@pytest.fixture
def warnings():
    messages = []
    sink_id = logger.add(messages.append, level="WARNING")
    yield messages
    logger.remove(sink_id)


class _FakeConnection:
    is_closed = False

    async def events(self):
        await asyncio.Event().wait()
        yield


def _make_service(**settings):
    service = stt_mod.MistralSTTService(
        api_key="test",
        settings=stt_mod.MistralSTTSettings(**settings),
    )
    service._receive_task = None
    service.create_task = lambda coro, name=None: coro.close()
    return service


@pytest.mark.asyncio
async def test_context_bias_forwarded_when_sdk_and_model_support_it():
    captured = {}

    async def connect(model, audio_format=None, target_streaming_delay_ms=None, context_bias=None):
        captured.update({"model": model, "context_bias": context_bias})
        return _FakeConnection()

    service = _make_service(model=BIAS_MODEL, context_bias=["Pipecat", "Voxtral"])
    realtime = types.SimpleNamespace(connect=connect)
    service._client = types.SimpleNamespace(audio=types.SimpleNamespace(realtime=realtime))

    await service._connect()

    assert captured["context_bias"] == ["Pipecat", "Voxtral"]
    assert captured["model"] == BIAS_MODEL


@pytest.mark.asyncio
async def test_context_bias_not_sent_to_unsupported_model(warnings):
    captured = {}

    async def connect(model, audio_format=None, target_streaming_delay_ms=None, **kwargs):
        captured.update(kwargs)
        return _FakeConnection()

    # The default 2602 model does not accept session-level context biasing.
    service = _make_service(context_bias=["Pipecat"])
    realtime = types.SimpleNamespace(connect=connect)
    service._client = types.SimpleNamespace(audio=types.SimpleNamespace(realtime=realtime))

    await service._connect()

    assert "context_bias" not in captured
    assert any("does not support context biasing" in str(m) for m in warnings)


@pytest.mark.asyncio
async def test_context_bias_skipped_when_sdk_lacks_support(warnings):
    captured = {}

    async def connect(model, audio_format=None, target_streaming_delay_ms=None):
        captured["model"] = model
        return _FakeConnection()

    service = _make_service(model=BIAS_MODEL, context_bias=["Pipecat"])
    realtime = types.SimpleNamespace(connect=connect)
    service._client = types.SimpleNamespace(audio=types.SimpleNamespace(realtime=realtime))

    await service._connect()

    assert captured["model"] == BIAS_MODEL
    assert any("mistralai>=3.6.0" in str(m) for m in warnings)
