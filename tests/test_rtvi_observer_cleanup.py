#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for RTVIObserver cleanup."""

import unittest

from loguru import logger

from pipecat.processors.frameworks.rtvi.observer import RTVIObserver, RTVIObserverParams


class _RecordingObserver(RTVIObserver):
    """An RTVIObserver that records the messages it sends."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.sent = []

    async def send_rtvi_message(self, model, exclude_none: bool = True):
        self.sent.append(model)


class TestRTVIObserverCleanup(unittest.IsolatedAsyncioTestCase):
    async def test_cleanup_can_run_twice_with_system_logs(self):
        # An observer removed from a worker and added back is cleaned up on
        # removal and again at shutdown.
        observer = _RecordingObserver(params=RTVIObserverParams(system_logs_enabled=True))
        logger.info("Before cleanup")
        await logger.complete()
        self.assertTrue(any(m.type == "system-log" for m in observer.sent))

        await observer.cleanup()
        await observer.cleanup()

        observer.sent.clear()
        logger.info("After cleanup")
        await logger.complete()
        self.assertEqual(observer.sent, [])
