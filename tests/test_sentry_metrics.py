#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the Sentry transactions SentryMetrics sends."""

from datetime import datetime
from unittest.mock import patch

import pytest

sentry_sdk = pytest.importorskip("sentry_sdk")

from sentry_sdk.transport import Transport  # noqa: E402

from pipecat.frames.frames import Frame, MetricsFrame, TextFrame  # noqa: E402
from pipecat.metrics.metrics import TTFBMetricsData  # noqa: E402
from pipecat.pipeline.worker import PipelineParams  # noqa: E402
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor  # noqa: E402
from pipecat.processors.metrics.sentry import SentryMetrics  # noqa: E402
from pipecat.tests.utils import run_test  # noqa: E402


class Transaction:
    """A sentry-sdk 2.x transaction, which only has finish()."""

    span_id = "span-id"
    name = "transaction"

    def __init__(self, start_timestamp: float | None, sampled: bool):
        self.start_timestamp = start_timestamp
        self.end_timestamp: float | None = None
        self.sampled = sampled
        self.finished = 0

    def finish(self, scope=None, end_timestamp: float | None = None):
        self.finished += 1
        self.end_timestamp = end_timestamp


class Span:
    """A sentry-sdk 3.x span, which ends with end(); its finish() is deprecated."""

    span_id = "span-id"
    name = "span"

    def __init__(self, sampled: bool):
        self.start_timestamp: float | None = None
        self.end_timestamp: float | None = None
        self.sampled = sampled
        self.ended = 0
        self.finished = 0

    def end(self, end_timestamp: float | None = None):
        self.ended += 1
        self.end_timestamp = end_timestamp

    def finish(self):
        self.finished += 1


class SentrySDK:
    """What both sentry-sdk versions share: initialization and flushing."""

    def __init__(self, initialized: bool = True, sampled: bool = True):
        self.initialized = initialized
        self.sampled = sampled
        self.flushes: list[float | None] = []
        # (op, name, transaction) for each transaction started, in order.
        self.started: list[tuple[str, str, Transaction | Span]] = []

    def is_initialized(self) -> bool:
        return self.initialized

    def flush(self, timeout: float | None = None):
        self.flushes.append(timeout)

    def ops(self) -> list[tuple[str, str]]:
        """The (op, name) of each transaction started, in order."""
        return [(op, name) for op, name, _ in self.started]


class SentrySDK2(SentrySDK):
    """sentry-sdk 2.x, which starts transactions with start_transaction()."""

    def start_transaction(
        self, *, op: str, name: str, start_timestamp: float | None = None
    ) -> Transaction:
        transaction = Transaction(start_timestamp, self.sampled)
        self.started.append((op, name, transaction))
        return transaction


class SentrySDK3(SentrySDK):
    """sentry-sdk 3.x, which has no start_transaction() and starts root spans instead."""

    def start_span(self, *, name: str, attributes: dict, parent_span, active: bool) -> Span:
        assert parent_span is None, "a transaction is a root span"
        assert active is False, "a transaction must not become the current span"
        assert list(attributes) == ["sentry.op"]
        span = Span(self.sampled)
        self.started.append((attributes["sentry.op"], name, span))
        return span


class SentrySDK31(SentrySDK3):
    """sentry-sdk 3.1, whose start_span() also takes the span's start."""

    def start_span(self, *, start_timestamp: float | None = None, **kwargs) -> Span:
        span = super().start_span(**kwargs)
        span.start_timestamp = start_timestamp
        return span


class MemoryTransport(Transport):
    """A sentry-sdk transport that keeps the transactions it would send."""

    def __init__(self):
        super().__init__()
        self.transactions: list[dict] = []

    def capture_envelope(self, envelope):
        self.transactions += [
            item.payload.json for item in envelope.items if item.type == "transaction"
        ]


class TimedProcessor(FrameProcessor):
    """Measures processing and TTFB for each text frame, reporting to Sentry."""

    def __init__(
        self, start_time: float | None = None, end_time: float | None = None, cancel: bool = False
    ):
        super().__init__(name="TestProcessor", metrics=SentryMetrics())
        self._start_time = start_time
        self._end_time = end_time
        self._cancel = cancel

    def can_generate_metrics(self) -> bool:
        return True

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TextFrame):
            await self.start_processing_metrics()
            await self.start_ttfb_metrics(start_time=self._start_time)
            if self._cancel:
                await self.cancel_ttfb_metrics()
            await self.stop_ttfb_metrics(end_time=self._end_time)
            await self.stop_processing_metrics()
        await self.push_frame(frame, direction)


async def _run(
    sdk: SentrySDK, texts: int, report_only_initial_ttfb: bool = False, **measurement
) -> list[float]:
    """Run a TimedProcessor on ``texts`` text frames with ``sdk`` as the Sentry SDK."""
    with patch("pipecat.processors.metrics.sentry.sentry_sdk", sdk):
        down, _ = await run_test(
            TimedProcessor(**measurement),
            frames_to_send=[TextFrame(f"text {i}") for i in range(texts)],
            pipeline_params=PipelineParams(
                enable_metrics=True,
                report_only_initial_ttfb=report_only_initial_ttfb,
                send_initial_empty_metrics=False,
            ),
        )
    return [
        data.value
        for frame in down
        if isinstance(frame, MetricsFrame)
        for data in frame.data
        if isinstance(data, TTFBMetricsData)
    ]


PROCESSING = ("processing", "Processing for TestProcessor")
TTFB = ("ttfb", "TTFB for TestProcessor")

SDKS = pytest.mark.parametrize("sdk_class", [SentrySDK2, SentrySDK3], ids=["sdk2", "sdk3"])


@pytest.mark.asyncio
@SDKS
async def test_only_the_initial_ttfb_is_sent_when_only_the_initial_one_is_reported(sdk_class):
    sdk = sdk_class()

    await _run(sdk, texts=2, report_only_initial_ttfb=True)

    assert sdk.ops() == [PROCESSING, TTFB, PROCESSING]


@pytest.mark.asyncio
@SDKS
async def test_every_ttfb_is_sent_when_every_one_is_reported(sdk_class):
    sdk = sdk_class()

    await _run(sdk, texts=2)

    assert sdk.ops() == [PROCESSING, TTFB, PROCESSING, TTFB]


@pytest.mark.asyncio
async def test_sentry_sdk_2_transactions_are_finished_and_flushed():
    sdk = SentrySDK2()

    await _run(sdk, texts=1)

    assert [transaction.finished for _, _, transaction in sdk.started] == [1, 1]
    assert sdk.flushes == [5.0]


@pytest.mark.asyncio
async def test_sentry_sdk_3_spans_are_ended_not_finished_and_flushed():
    sdk = SentrySDK3()

    await _run(sdk, texts=1)

    assert [(span.ended, span.finished) for _, _, span in sdk.started] == [(1, 0), (1, 0)]
    assert sdk.flushes == [5.0]


@pytest.mark.asyncio
async def test_nothing_is_sent_when_sentry_is_not_initialized():
    sdk = SentrySDK2(initialized=False)

    await _run(sdk, texts=1)

    assert sdk.started == []
    assert sdk.flushes == []


@pytest.mark.asyncio
@pytest.mark.parametrize("sdk_class", [SentrySDK2, SentrySDK31], ids=["sdk2", "sdk3.1"])
@pytest.mark.parametrize(
    "start_time, end_time", [(None, None), (0.0, None), (1.0, 1.5)], ids=["now", "zero", "given"]
)
async def test_the_ttfb_transaction_spans_the_reported_ttfb(sdk_class, start_time, end_time):
    sdk = sdk_class()

    [ttfb] = await _run(sdk, texts=1, start_time=start_time, end_time=end_time)

    [transaction] = [transaction for op, _, transaction in sdk.started if op == "ttfb"]
    assert transaction.end_timestamp - transaction.start_timestamp == ttfb
    if end_time:
        assert (transaction.start_timestamp, transaction.end_timestamp) == (start_time, end_time)


@pytest.mark.asyncio
@pytest.mark.skipif(not hasattr(sentry_sdk, "start_transaction"), reason="reads 2.x transactions")
async def test_a_real_client_sends_the_reported_ttfb():
    transport = MemoryTransport()
    client = sentry_sdk.Client(
        dsn="https://key@example.invalid/1",
        traces_sample_rate=1.0,
        transport=transport,
        default_integrations=False,
        auto_enabling_integrations=False,
    )
    sentry_sdk.get_global_scope().set_client(client)
    try:
        assert await _run(sentry_sdk, texts=1, start_time=1.0, end_time=1.5) == [0.5]
    finally:
        sentry_sdk.get_global_scope().set_client(None)
        client.close()

    [transaction] = [t for t in transport.transactions if t["contexts"]["trace"]["op"] == "ttfb"]
    start, end = (
        datetime.fromisoformat(transaction[key]).timestamp()
        for key in ("start_timestamp", "timestamp")
    )
    assert (start, end) == (1.0, 1.5)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "measurement",
    [{"start_time": 2.0, "end_time": 1.0}, {"cancel": True}],
    ids=["refused", "cancelled"],
)
@pytest.mark.parametrize(
    "sampled, ended", [(True, 0), (False, 1)], ids=["sampled-dropped", "unsampled-ended"]
)
async def test_no_transaction_is_sent_for_a_ttfb_that_is_not_reported(measurement, sampled, ended):
    sdk = SentrySDK3(sampled=sampled)

    assert await _run(sdk, texts=1, **measurement) == []

    [span] = [span for op, _, span in sdk.started if op == "ttfb"]
    assert span.ended == ended
