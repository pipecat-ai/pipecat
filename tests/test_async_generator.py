#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import unittest

from pipecat.frames.frames import Frame, TextFrame
from pipecat.processors.async_generator import AsyncGeneratorProcessor
from pipecat.serializers.base_serializer import FrameSerializer
from pipecat.tests.utils import run_test


class _SplittingSerializer(FrameSerializer):
    """Serializes a TextFrame as one payload per word."""

    async def serialize(self, frame: Frame) -> list[str | bytes]:
        if isinstance(frame, TextFrame):
            return frame.text.split()
        return []

    async def deserialize(self, data: str | bytes) -> Frame | None:
        return None


class TestAsyncGeneratorProcessor(unittest.IsolatedAsyncioTestCase):
    async def test_every_payload_of_a_list_is_yielded_in_order(self):
        processor = AsyncGeneratorProcessor(serializer=_SplittingSerializer())

        await run_test(
            processor,
            frames_to_send=[TextFrame(text="hello there"), TextFrame(text="world")],
            expected_down_frames=[TextFrame, TextFrame],
        )

        payloads = [payload async for payload in processor.generator()]
        self.assertEqual(payloads, ["hello", "there", "world"])


if __name__ == "__main__":
    unittest.main()
