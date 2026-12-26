#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the Sentry transactions SentryMetrics sends."""

from unittest.mock import patch

import pytest

pytest.importorskip("sentry_sdk")

from pipecat.frames.frames import Frame, TextFrame  # noqa: E402
from pipecat.pipeline.worker import PipelineParams  # noqa: E402
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor  # noqa: E402
from pipecat.processors.metrics.sentry import SentryMetrics  # noqa: E402
from pipecat.tests.utils import run_test  # noqa: E402


class Transaction:
    """A sentry-sdk 2.x transaction, which only has finish()."""

    span_id = "span-id"
    name = "transaction"

    def __init__(self):
        self.finished = 0

    def finish(self):
        self.finished += 1


class Span:
    """A sentry-sdk 3.x span, which ends with end(); its finish() is deprecated."""

    span_id = "span-id"
    name = "span"

    def __init__(self):
        self.ended = 0
        self.finished = 0

    def end(self):
        self.ended += 1

    def finish(self):
        self.finished += 1


class SentrySDK:
    """What both sentry-sdk versions share: initialization and flushing."""

    def __init__(self, initialized: bool = True):
        self.initialized = initialized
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

    def start_transaction(self, *, op: str, name: str) -> Transaction:
        transaction = Transaction()
        self.started.append((op, name, transaction))
        return transaction


class SentrySDK3(SentrySDK):
    """sentry-sdk 3.x, which has no start_transaction() and starts root spans instead."""

    def start_span(self, *, name: str, attributes: dict, parent_span, active: bool) -> Span:
        assert parent_span is None, "a transaction is a root span"
        assert active is False, "a transaction must not become the current span"
        assert list(attributes) == ["sentry.op"]
        span = Span()
        self.started.append((attributes["sentry.op"], name, span))
        return span


class TimedProcessor(FrameProcessor):
    """Measures processing and TTFB for each text frame, reporting to Sentry."""

    def __init__(self):
        super().__init__(name="TestProcessor", metrics=SentryMetrics())

    def can_generate_metrics(self) -> bool:
        return True

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TextFrame):
            await self.start_processing_metrics()
            await self.start_ttfb_metrics()
            await self.stop_ttfb_metrics()
            await self.stop_processing_metrics()
        await self.push_frame(frame, direction)


async def _run(sdk: SentrySDK, texts: int, report_only_initial_ttfb: bool = False):
    """Run a TimedProcessor on ``texts`` text frames with ``sdk`` as the Sentry SDK."""
    with patch("pipecat.processors.metrics.sentry.sentry_sdk", sdk):
        await run_test(
            TimedProcessor(),
            frames_to_send=[TextFrame(f"text {i}") for i in range(texts)],
            pipeline_params=PipelineParams(
                enable_metrics=True, report_only_initial_ttfb=report_only_initial_ttfb
            ),
        )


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
