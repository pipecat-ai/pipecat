#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Sentry integration for frame processor metrics."""

import asyncio
import time

from loguru import logger

from pipecat.utils.asyncio.task_manager import BaseTaskManager

try:
    import sentry_sdk
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error('In order to use Sentry, you need to `uv add "pipecat-ai[sentry]"`.')
    raise ImportError(f"Missing module: {e}") from e

from pipecat.processors.metrics.frame_processor_metrics import FrameProcessorMetrics


def _start_transaction(*, op: str, name: str, start_timestamp: float | None = None):
    """Start a Sentry transaction on both sentry-sdk 2.x and 3.x.

    sentry-sdk 3.0 removed ``start_transaction``; a span started with
    ``start_span`` carries the operation in its ``sentry.op`` attribute
    instead. ``parent_span=None`` makes the span a root even when another span
    is active, like a 2.x transaction, and ``active=False`` keeps it from
    becoming the current span. sentry-sdk 3.0 spans can't be given a start, so
    there the span starts now.
    """
    if hasattr(sentry_sdk, "start_transaction"):
        return sentry_sdk.start_transaction(op=op, name=name, start_timestamp=start_timestamp)
    kwargs = {"name": name, "attributes": {"sentry.op": op}, "parent_span": None, "active": False}
    try:
        return sentry_sdk.start_span(**kwargs, start_timestamp=start_timestamp)
    except TypeError:
        return sentry_sdk.start_span(**kwargs)


def _end_transaction(tx, end_timestamp: float | None):
    """End a transaction started by :func:`_start_transaction`.

    sentry-sdk 3.x spans end with ``end()`` (their ``finish()`` is deprecated);
    2.x transactions only have ``finish()``, whose first parameter is the scope.
    """
    if hasattr(tx, "end"):
        tx.end(end_timestamp=end_timestamp)
    else:
        tx.finish(end_timestamp=end_timestamp)


class SentryMetrics(FrameProcessorMetrics):
    """Frame processor metrics integration with Sentry monitoring.

    Extends FrameProcessorMetrics to send time-to-first-byte (TTFB) and
    processing metrics as Sentry transactions for performance monitoring
    and debugging.
    """

    def __init__(self):
        """Initialize the Sentry metrics collector.

        Sets up internal state for tracking transactions and verifies
        Sentry SDK initialization status.
        """
        super().__init__()
        self._ttfb_metrics_tx = None
        self._processing_metrics_tx = None
        self._sentry_available = sentry_sdk.is_initialized()
        if not self._sentry_available:
            logger.warning("Sentry SDK not initialized. Sentry features will be disabled.")
        self._sentry_task = None

    async def setup(self, task_manager: BaseTaskManager):
        """Setup the Sentry metrics system.

        Args:
            task_manager: The task manager to use for background operations.
        """
        await super().setup(task_manager)
        if self._sentry_available:
            self._sentry_queue = asyncio.Queue()
            self._sentry_task = self.create_task(self._sentry_task_handler())

    async def cleanup(self):
        """Clean up Sentry resources and flush pending transactions.

        Ensures all pending transactions are sent to Sentry before shutdown.
        """
        await super().cleanup()
        if self._sentry_task:
            await self._sentry_queue.put(None)
            await self._sentry_task
            self._sentry_task = None
            logger.trace(f"{self} Flushing Sentry metrics")
            sentry_sdk.flush(timeout=5.0)

    async def start_ttfb_metrics(
        self, *, start_time: float | None = None, report_only_initial_ttfb: bool
    ):
        """Start tracking time-to-first-byte metrics.

        Args:
            start_time: Optional start timestamp override.
            report_only_initial_ttfb: Whether to report only the initial TTFB measurement.
        """
        # The base class clears this flag once the initial TTFB is measured, so
        # read it first.
        should_report_ttfb = self._should_report_ttfb
        start_time = start_time or time.time()
        await super().start_ttfb_metrics(
            start_time=start_time, report_only_initial_ttfb=report_only_initial_ttfb
        )

        if should_report_ttfb and self._sentry_available:
            self._ttfb_metrics_tx = _start_transaction(
                op="ttfb", name=f"TTFB for {self._processor_name()}", start_timestamp=start_time
            )
            logger.debug(
                f"{self} Sentry transaction started (ID: {self._ttfb_metrics_tx.span_id} Name: {self._ttfb_metrics_tx.name})"
            )

    async def stop_ttfb_metrics(self, *, end_time: float | None = None):
        """Stop tracking time-to-first-byte metrics.

        Args:
            end_time: Optional end timestamp override.

        Returns:
            MetricsFrame produced by the base class, or None if not measuring.
            Returning the frame is required so ``FrameProcessor.stop_ttfb_metrics``
            can push it downstream to observers.
        """
        end_time = end_time or time.time()
        frame = await super().stop_ttfb_metrics(end_time=end_time)

        if self._sentry_available and self._ttfb_metrics_tx:
            # A sampled transaction is sent when it ends, so one whose TTFB the base
            # class did not report is dropped. An unsampled one is still ended: on
            # sentry-sdk 3 it stays the scope's current span until it ends.
            if frame or not self._ttfb_metrics_tx.sampled:
                await self._sentry_queue.put((self._ttfb_metrics_tx, end_time))
            self._ttfb_metrics_tx = None

        return frame

    async def start_processing_metrics(self, *, start_time: float | None = None):
        """Start tracking frame processing metrics.

        Args:
            start_time: Optional start timestamp override.
        """
        await super().start_processing_metrics(start_time=start_time)

        if self._sentry_available:
            self._processing_metrics_tx = _start_transaction(
                op="processing", name=f"Processing for {self._processor_name()}"
            )
            logger.debug(
                f"{self} Sentry transaction started (ID: {self._processing_metrics_tx.span_id} Name: {self._processing_metrics_tx.name})"
            )

    async def stop_processing_metrics(self, *, end_time: float | None = None):
        """Stop tracking frame processing metrics.

        Args:
            end_time: Optional end timestamp override.

        Returns:
            MetricsFrame produced by the base class, or None if not measuring.
            Returning the frame is required so ``FrameProcessor.stop_processing_metrics``
            can push it downstream to observers.
        """
        frame = await super().stop_processing_metrics(end_time=end_time)

        if self._sentry_available and self._processing_metrics_tx:
            await self._sentry_queue.put((self._processing_metrics_tx, None))
            self._processing_metrics_tx = None

        return frame

    async def _sentry_task_handler(self):
        """Background task handler for completing Sentry transactions."""
        running = True
        while running:
            item = await self._sentry_queue.get()
            if item:
                await self.task_manager.get_event_loop().run_in_executor(
                    None, _end_transaction, *item
                )
            running = item is not None
            self._sentry_queue.task_done()
