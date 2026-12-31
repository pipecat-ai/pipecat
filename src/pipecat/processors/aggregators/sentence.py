#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Text sentence aggregation processor for Pipecat.

This module provides a frame processor that accumulates text frames into
complete sentences, only outputting when a sentence-ending pattern is detected.
"""

from pipecat.frames.frames import (
    EagerTranscriptionFrame,
    EndFrame,
    Frame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    TextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.utils.string import match_endofsentence


class SentenceAggregator(FrameProcessor):
    """Aggregates text frames into complete sentences.

    This processor accumulates incoming text frames until a sentence-ending
    pattern is detected, then outputs the complete sentence as a single frame.
    Useful for ensuring downstream processors receive coherent, complete sentences
    rather than fragmented text.

    Frame input/output::

        TextFrame("Hello,") -> None
        TextFrame(" world.") -> TextFrame("Hello, world.")
    """

    def __init__(self):
        """Initialize the sentence aggregator.

        Sets up internal state for accumulating text frames into complete sentences.
        """
        super().__init__()
        self._aggregation = ""

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process incoming frames and aggregate text into complete sentences.

        Args:
            frame: The incoming frame to process.
            direction: The direction of frame flow in the pipeline.
        """
        await super().process_frame(frame, direction)

        # We ignore interim and eager (provisional) transcriptions at this point.
        if isinstance(frame, (InterimTranscriptionFrame, EagerTranscriptionFrame)):
            return

        if isinstance(frame, TextFrame):
            self._aggregation += frame.text
            # A frame can hold the end of one sentence and the start of the
            # next; push each finished sentence on its own and keep the rest.
            end = match_endofsentence(self._aggregation)
            while end:
                # Keep the whitespace that follows the sentence with it, so the
                # next one does not start with a space.
                split = end
                while split < len(self._aggregation) and self._aggregation[split].isspace():
                    split += 1
                await self.push_frame(TextFrame(self._aggregation[:split]))
                self._aggregation = self._aggregation[split:]
                end = match_endofsentence(self._aggregation)
        elif isinstance(frame, InterruptionFrame):
            self._aggregation = ""
            await self.push_frame(frame, direction)
        elif isinstance(frame, EndFrame):
            if self._aggregation:
                await self.push_frame(TextFrame(self._aggregation))
            await self.push_frame(frame)
        else:
            await self.push_frame(frame, direction)
