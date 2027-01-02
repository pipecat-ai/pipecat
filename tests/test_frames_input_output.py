#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import inspect

from pipecat.frames import frames
from pipecat.frames.frames import (
    Frame,
    InputFrame,
    InputTransportStartAudioStreamingFrame,
    LLMConfigureOutputFrame,
    OutputFrame,
    OutputTransportReadyFrame,
)

# Named after a transport side without being a frame that crosses it.
_NOT_TRANSPORT_FRAMES = {
    InputTransportStartAudioStreamingFrame,
    LLMConfigureOutputFrame,
    OutputTransportReadyFrame,
}


def _frame_classes() -> list[type[Frame]]:
    return [
        cls
        for cls in vars(frames).values()
        if inspect.isclass(cls) and issubclass(cls, Frame) and cls not in _NOT_TRANSPORT_FRAMES
    ]


def test_input_frames_are_marked_as_input():
    unmarked = [
        cls.__name__
        for cls in _frame_classes()
        if cls.__name__.startswith("Input") and not issubclass(cls, InputFrame)
    ]
    assert unmarked == []


def test_output_frames_are_marked_as_output():
    unmarked = [
        cls.__name__
        for cls in _frame_classes()
        if cls.__name__.startswith("Output") and not issubclass(cls, OutputFrame)
    ]
    assert unmarked == []


def test_no_frame_is_both_input_and_output():
    both = [
        cls.__name__
        for cls in _frame_classes()
        if issubclass(cls, InputFrame) and issubclass(cls, OutputFrame)
    ]
    assert both == []
