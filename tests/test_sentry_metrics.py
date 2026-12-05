#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the Sentry transactions SentryMetrics sends."""

import asyncio
import concurrent.futures
import time
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

sentry_sdk = pytest.importorskip("sentry_sdk")

from pipecat.processors.metrics.sentry import SentryMetrics  # noqa: E402
from pipecat.utils.asyncio.task_manager import TaskManager  # noqa: E402


class _MemoryTransport(sentry_sdk.Transport):
    def __init__(self):
        super().__init__()
        self.envelopes = []

    def capture_envelope(self, envelope):
        self.envelopes.append(envelope)


@pytest.fixture
def sentry_transport():
    transport = _MemoryTransport()
    sentry_sdk.init(transport=transport, traces_sample_rate=1.0, default_integrations=False)
    yield transport
    sentry_sdk.get_client().close()
    sentry_sdk.get_global_scope().set_client(None)


async def _sentry_metrics() -> SentryMetrics:
    metrics = SentryMetrics()
    metrics.set_processor_name("TestProcessor")
    await metrics.setup(TaskManager())
    return metrics


def _durations(transport: _MemoryTransport, op: str) -> list[float]:
    durations = []
    for envelope in transport.envelopes:
        event = envelope.get_transaction_event()
        if event and event["contexts"]["trace"]["op"] == op:
            end = datetime.fromisoformat(event["timestamp"])
            start = datetime.fromisoformat(event["start_timestamp"])
            durations.append((end - start).total_seconds())
    return durations


async def _ttfb_transactions(report_only_initial_ttfb: bool, measurements: int) -> MagicMock:
    """Measure TTFB a number of times and return the patched start_transaction."""
    with (
        patch.object(sentry_sdk, "is_initialized", return_value=True),
        patch.object(sentry_sdk, "start_transaction") as start_transaction,
        patch.object(sentry_sdk, "flush"),
    ):
        metrics = SentryMetrics()
        metrics.set_processor_name("TestProcessor")
        await metrics.setup(TaskManager())
        for _ in range(measurements):
            await metrics.start_ttfb_metrics(report_only_initial_ttfb=report_only_initial_ttfb)
            await metrics.stop_ttfb_metrics()
        await metrics.cleanup()
    return start_transaction


@pytest.mark.asyncio
async def test_only_the_initial_ttfb_is_sent_when_only_the_initial_one_is_reported():
    start_transaction = await _ttfb_transactions(report_only_initial_ttfb=True, measurements=2)

    start_transaction.assert_called_once_with(
        op="ttfb", name="TTFB for TestProcessor", start_timestamp=pytest.approx(time.time(), abs=1)
    )
    start_transaction.return_value.finish.assert_called_once()


@pytest.mark.asyncio
async def test_every_ttfb_is_sent_when_every_one_is_reported():
    start_transaction = await _ttfb_transactions(report_only_initial_ttfb=False, measurements=2)

    assert start_transaction.call_count == 2
    assert start_transaction.return_value.finish.call_count == 2


@pytest.mark.asyncio
async def test_ttfb_transaction_covers_the_reported_interval(sentry_transport):
    metrics = await _sentry_metrics()
    now = time.time()
    await metrics.start_processing_metrics()
    await metrics.start_ttfb_metrics(start_time=now - 0.5, report_only_initial_ttfb=False)
    frame = await metrics.stop_ttfb_metrics(end_time=now - 0.2)
    await metrics.stop_processing_metrics()
    await metrics.cleanup()

    assert _durations(sentry_transport, "ttfb") == [pytest.approx(frame.data[0].value, abs=1e-3)]
    assert len(_durations(sentry_transport, "processing")) == 1


@pytest.mark.asyncio
async def test_ttfb_transaction_ends_when_the_measurement_stops(sentry_transport):
    loop = asyncio.get_running_loop()
    loop.set_default_executor(concurrent.futures.ThreadPoolExecutor(max_workers=1))
    metrics = await _sentry_metrics()
    await metrics.start_ttfb_metrics(report_only_initial_ttfb=False)
    loop.run_in_executor(None, time.sleep, 0.2)
    frame = await metrics.stop_ttfb_metrics()
    await metrics.cleanup()

    assert _durations(sentry_transport, "ttfb") == [pytest.approx(frame.data[0].value, abs=1e-3)]


@pytest.mark.asyncio
async def test_no_ttfb_transaction_for_a_refused_measurement(sentry_transport):
    metrics = await _sentry_metrics()
    now = time.time()
    await metrics.start_ttfb_metrics(start_time=now, report_only_initial_ttfb=False)
    await metrics.stop_ttfb_metrics(end_time=now - 1)
    await metrics.cleanup()

    assert _durations(sentry_transport, "ttfb") == []


@pytest.mark.asyncio
async def test_no_ttfb_transaction_for_a_cancelled_measurement(sentry_transport):
    metrics = await _sentry_metrics()
    await metrics.start_ttfb_metrics(report_only_initial_ttfb=False)
    await metrics.cancel_ttfb_metrics()
    await metrics.stop_ttfb_metrics()
    await metrics.cleanup()

    assert _durations(sentry_transport, "ttfb") == []
