#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the Google RTVI processor and observer."""

import unittest
from unittest.mock import AsyncMock

from pipecat.frames.frames import LLMFullResponseStartFrame
from pipecat.observers.base_observer import FramePushed
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi.observer import RTVIObserverParams
from pipecat.services.google.rtvi import GoogleRTVIObserver, GoogleRTVIProcessor


class TestGoogleRTVIProcessor(unittest.IsolatedAsyncioTestCase):
    async def test_observer_gets_the_params(self):
        """The observer sends bot LLM messages only when its params enable them."""
        for enabled in (True, False):
            with self.subTest(bot_llm_enabled=enabled):
                params = RTVIObserverParams(bot_llm_enabled=enabled, metrics_enabled=False)
                observer = GoogleRTVIProcessor().create_rtvi_observer(params=params)
                self.assertIsInstance(observer, GoogleRTVIObserver)
                observer.send_rtvi_message = AsyncMock()
                source = FrameProcessor()

                await observer.on_push_frame(
                    FramePushed(
                        source=source,
                        destination=source,
                        frame=LLMFullResponseStartFrame(),
                        direction=FrameDirection.DOWNSTREAM,
                        timestamp=0,
                    )
                )

                self.assertEqual(observer.send_rtvi_message.await_count, int(enabled))


if __name__ == "__main__":
    unittest.main()
