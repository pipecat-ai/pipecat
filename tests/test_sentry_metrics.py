#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the Sentry transactions SentryMetrics sends."""

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from unittest.mock import ANY, MagicMock, patch

import pytest

sentry_sdk = pytest.importorskip("sentry_sdk")

from pipecat.processors.metrics import sentry as sentry_metrics  # noqa: E402
from pipecat.processors.metrics.sentry import SentryMetrics  # noqa: E402
from pipecat.utils.asyncio.task_manager import TaskManager  # noqa: E402


async def _ttfb_transactions(report_only_initial_ttfb: bool, measurements: int) -> MagicMock:
    """Measure TTFB a number of times and return the patched start_transaction."""
    with (
        patch.object(sentry_sdk, "is_initialized", return_value=True),
        patch.object(
            sentry_metrics,
            "_start_transaction",
            return_value=MagicMock(spec=["finish", "span_id", "name"]),  # a 2.x transaction
        ) as start_transaction,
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
        op="ttfb", name="TTFB for TestProcessor", start_timestamp=ANY
    )
    start_transaction.return_value.finish.assert_called_once()


@pytest.mark.asyncio
async def test_every_ttfb_is_sent_when_every_one_is_reported():
    start_transaction = await _ttfb_transactions(report_only_initial_ttfb=False, measurements=2)

    assert start_transaction.call_count == 2
    assert start_transaction.return_value.finish.call_count == 2


@pytest.mark.asyncio
async def test_ttfb_is_reported_when_sentry_returns_a_span_without_a_name():
    # sentry-sdk 2.x returns a NoOpSpan, which has no name, with instrumenter="otel".
    no_op_span = MagicMock(spec=["finish", "span_id"])
    with (
        patch.object(sentry_sdk, "is_initialized", return_value=True),
        patch.object(sentry_metrics, "_start_transaction", return_value=no_op_span),
        patch.object(sentry_sdk, "flush"),
    ):
        metrics = await _sentry_metrics()
        await metrics.start_ttfb_metrics(report_only_initial_ttfb=False)
        frame = await metrics.stop_ttfb_metrics()
        await metrics.cleanup()

    assert frame is not None
    no_op_span.finish.assert_called_once()


def test_start_transaction_uses_start_transaction_on_sentry_sdk_2():
    with patch.object(sentry_metrics, "sentry_sdk") as sdk:
        tx = sentry_metrics._start_transaction(op="ttfb", name="TTFB for TestProcessor")

    sdk.start_transaction.assert_called_once_with(
        op="ttfb", name="TTFB for TestProcessor", start_timestamp=None
    )
    assert tx is sdk.start_transaction.return_value


def test_start_transaction_uses_an_inactive_root_span_on_sentry_sdk_3():
    sdk = MagicMock(spec=["start_span"])  # sentry-sdk 3 has no start_transaction
    with patch.object(sentry_metrics, "sentry_sdk", sdk):
        tx = sentry_metrics._start_transaction(op="ttfb", name="TTFB for TestProcessor")

    sdk.start_span.assert_called_once_with(
        name="TTFB for TestProcessor",
        attributes={"sentry.op": "ttfb"},
        parent_span=None,
        active=False,
    )
    assert tx is sdk.start_span.return_value


def test_start_transaction_passes_the_start_to_a_sentry_sdk_3_1_span():
    sdk = MagicMock(spec=["start_span", "traces"])  # sentry-sdk 3 has no start_transaction
    sdk.traces.start_span = lambda *, name, attributes, parent_span, active, start_timestamp: None
    with patch.object(sentry_metrics, "sentry_sdk", sdk):
        sentry_metrics._start_transaction(op="ttfb", name="TTFB", start_timestamp=1.5)

    sdk.start_span.assert_called_once_with(
        name="TTFB",
        attributes={"sentry.op": "ttfb"},
        parent_span=None,
        active=False,
        start_timestamp=1.5,
    )


def test_start_transaction_sets_the_start_of_a_sentry_sdk_3_0_span():
    sdk = MagicMock(spec=["start_span", "traces"])  # sentry-sdk 3 has no start_transaction
    sdk.traces.start_span = lambda *, name, attributes, parent_span, active: None
    with patch.object(sentry_metrics, "sentry_sdk", sdk):
        span = sentry_metrics._start_transaction(op="ttfb", name="TTFB", start_timestamp=1.5)

    assert span._start_timestamp == datetime.fromtimestamp(1.5, UTC)


def test_end_transaction_finishes_a_sentry_sdk_2_transaction():
    tx = MagicMock(spec=["finish"])
    sentry_metrics._end_transaction(tx, 2.5)

    tx.finish.assert_called_once_with(end_timestamp=2.5)


def test_end_transaction_ends_a_sentry_sdk_3_span():
    span = MagicMock(spec=["end", "finish"])  # finish() is deprecated on 3.x
    sentry_metrics._end_transaction(span, 2.5)

    span.end.assert_called_once_with(end_timestamp=2.5)
    span.finish.assert_not_called()


@pytest.fixture
def sentry_envelopes():
    """Run a real sentry-sdk client whose transport keeps envelopes in memory."""
    envelopes = []

    class InMemoryTransport(sentry_sdk.Transport):
        def capture_envelope(self, envelope):
            envelopes.append(envelope)

    sentry_sdk.init(
        dsn="https://key@example.com/1",
        transport=InMemoryTransport,
        traces_sample_rate=1.0,
        default_integrations=False,
    )
    yield envelopes
    sentry_sdk.get_client().close()
    sentry_sdk.get_global_scope().set_client(None)


def _intervals(envelopes) -> list[tuple[float, float]]:
    """Return the start and end of each transaction (sentry-sdk 2.x) or span (3.x) sent."""
    intervals = []
    for item in (item for envelope in envelopes for item in envelope.items):
        payload = item.payload.json
        if item.type == "transaction":
            start = datetime.fromisoformat(payload["start_timestamp"]).timestamp()
            intervals.append((start, datetime.fromisoformat(payload["timestamp"]).timestamp()))
        elif item.type == "span":
            intervals += [
                (span["start_timestamp"], span["end_timestamp"]) for span in payload["items"]
            ]
    return intervals


async def _sentry_metrics() -> SentryMetrics:
    metrics = SentryMetrics()
    metrics.set_processor_name("TestProcessor")
    await metrics.setup(TaskManager())
    return metrics


@pytest.mark.asyncio
@pytest.mark.parametrize("end_offset", [0.5, None], ids=["start and end", "start only"])
async def test_ttfb_transaction_spans_the_reported_interval(sentry_envelopes, end_offset):
    # Transactions end in the executor; keep its one worker busy so a late end shows.
    loop = asyncio.get_running_loop()
    loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
    metrics = await _sentry_metrics()
    start = time.time() - 1.0
    await metrics.start_ttfb_metrics(start_time=start, report_only_initial_ttfb=False)
    end_time = None if end_offset is None else start + end_offset
    busy = loop.run_in_executor(None, time.sleep, 0.2)
    frame = await metrics.stop_ttfb_metrics(end_time=end_time)
    await metrics.cleanup()
    await busy

    [interval] = _intervals(sentry_envelopes)
    assert interval == pytest.approx((start, start + frame.data[0].value), abs=1e-3)


@pytest.mark.asyncio
async def test_no_transaction_is_sent_for_a_ttfb_that_is_not_reported(sentry_envelopes):
    metrics = await _sentry_metrics()
    # Refused: the end predates the start.
    await metrics.start_ttfb_metrics(report_only_initial_ttfb=False)
    await metrics.stop_ttfb_metrics(end_time=time.time() - 1.0)
    await metrics.start_ttfb_metrics(report_only_initial_ttfb=False)
    await metrics.cancel_ttfb_metrics()
    await metrics.stop_ttfb_metrics()
    await metrics.cleanup()

    assert _intervals(sentry_envelopes) == []
