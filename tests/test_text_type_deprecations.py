#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the deprecated names of ``text_type``."""

import importlib
from abc import ABC
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from unittest.mock import AsyncMock

import pytest

import pipecat.processors.frameworks.rtvi.models as RTVI
from pipecat.frames.frames import (
    AggregatedTextFrame,
    AggregatedTextProgressFrame,
    BotStartedSpeakingFrame,
    Frame,
    TTSTextFrame,
)
from pipecat.observers.base_observer import FramePushed
from pipecat.processors.frame_processor import FrameDirection
from pipecat.processors.frameworks.rtvi.observer import RTVIObserver, RTVIObserverParams
from pipecat.services.tts_service import TTSService
from pipecat.tests.utils import run_test
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams
from pipecat.utils.text.base_text_aggregator import TextType


class _TestTTSService(TTSService):
    """Records the text it is asked to synthesize, and synthesizes nothing."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.spoken: list[str] = []

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        self.spoken.append(text)
        yield None


@dataclass
class _AppTextFrame(TTSTextFrame):
    extra: int = 0


class _AbstractAppTextFrame(_AppTextFrame, ABC):
    pass


async def _transform(text: str, text_type: str) -> str:
    return text.upper()


async def _bot_output_transform(text, text_type, accumulated_text=None, remaining_text=None):
    return RTVI.BotOutputTransformResult(text=text.upper())


@pytest.mark.parametrize("frame_cls", [AggregatedTextFrame, TTSTextFrame])
def test_aggregated_by_keyword_sets_text_type(frame_cls):
    with pytest.warns(DeprecationWarning, match="is deprecated since 1.13.0"):
        frame = frame_cls("Hello.", aggregated_by=TextType.WORD)
    assert frame.text_type == TextType.WORD


@pytest.mark.parametrize("frame_cls", [_AppTextFrame, _AbstractAppTextFrame])
def test_aggregated_by_keyword_on_a_subclass(frame_cls):
    with pytest.warns(DeprecationWarning, match="`AggregatedTextFrame.aggregated_by`"):
        frame = frame_cls("Hello.", aggregated_by="status", extra=1)
    assert (frame.text_type, frame.extra) == ("status", 1)


def test_text_type_by_position():
    frame = TTSTextFrame("Hello.", TextType.WORD)
    assert frame.text_type == TextType.WORD


def test_reading_aggregated_by_returns_text_type():
    frame = AggregatedTextFrame("Hello.", text_type="status")
    with pytest.warns(DeprecationWarning, match="`AggregatedTextFrame.aggregated_by`"):
        assert frame.aggregated_by == "status"


def test_assigning_aggregated_by_sets_text_type():
    frame = TTSTextFrame("Hello.", text_type=TextType.SENTENCE)
    with pytest.warns(DeprecationWarning, match="`AggregatedTextFrame.aggregated_by`"):
        frame.aggregated_by = "status"
    assert frame.text_type == "status"


def test_progress_frame_aggregated_by():
    with pytest.warns(DeprecationWarning, match="`AggregatedTextProgressFrame"):
        frame = AggregatedTextProgressFrame(
            segment_id=1,
            context_id="ctx",
            text="Hello there.",
            aggregated_by="status",
            accumulated_text="Hello",
            remaining_text=" there.",
        )
    assert frame.text_type == "status"
    with pytest.warns(DeprecationWarning, match="`AggregatedTextProgressFrame.aggregated_by`"):
        frame.aggregated_by = TextType.SENTENCE
    assert frame.text_type == TextType.SENTENCE


def test_rtvi_observer_params_skip_aggregator_types():
    with pytest.warns(DeprecationWarning, match="`RTVIObserverParams.skip_aggregator_types`"):
        params = RTVIObserverParams(skip_aggregator_types=["status"])
    assert params.skip_text_types == ["status"]


async def _bot_outputs(observer: RTVIObserver, *segments: tuple[str, str]) -> list[str]:
    """The bot-output texts the observer sends for spoken segments of the given text and type."""
    observer.send_rtvi_message = AsyncMock()
    transport = BaseOutputTransport(TransportParams())
    frames: list[Frame] = [BotStartedSpeakingFrame()]
    for text, text_type in segments:
        segment = AggregatedTextFrame(text, text_type, context_id="turn")
        segment.will_be_spoken = True
        frames.append(segment)
    for frame in frames:
        await observer.on_push_frame(
            FramePushed(
                source=transport,
                destination=transport,
                frame=frame,
                direction=FrameDirection.DOWNSTREAM,
                timestamp=0,
                first_push=True,
            )
        )
    return [
        call.args[0].data.text
        for call in observer.send_rtvi_message.await_args_list
        if isinstance(call.args[0], RTVI.BotOutputMessage)
    ]


@pytest.mark.asyncio
async def test_rtvi_observer_transformer_aggregation_type():
    segments = (("Hold on.", "status"), ("Hello.", TextType.SENTENCE))
    observer = RTVIObserver()
    with pytest.warns(DeprecationWarning, match="`aggregation_type` is deprecated"):
        observer.add_bot_output_transformer(_bot_output_transform, aggregation_type="status")
    assert await _bot_outputs(observer, *segments) == ["HOLD ON.", "Hello."]
    with pytest.warns(DeprecationWarning, match="`aggregation_type` is deprecated"):
        observer.remove_bot_output_transformer(_bot_output_transform, aggregation_type="status")
    assert await _bot_outputs(observer, *segments) == ["Hold on.", "Hello."]


async def _spoken(tts: _TestTTSService, *segments: tuple[str, str]) -> list[str]:
    """The text the TTS service synthesizes for segments of the given text and type."""
    await run_test(
        tts, frames_to_send=[AggregatedTextFrame(text, text_type) for text, text_type in segments]
    )
    return tts.spoken


@pytest.mark.asyncio
async def test_tts_service_skip_aggregator_types():
    with pytest.warns(DeprecationWarning, match="`skip_aggregator_types` is deprecated"):
        tts = _TestTTSService(skip_aggregator_types=["status"])
    assert await _spoken(tts, ("Hold on.", "status"), ("Hello.", TextType.SENTENCE)) == ["Hello."]


@pytest.mark.asyncio
async def test_tts_service_transformer_aggregation_type():
    segments = (("Hold on.", "status"), ("Hello.", TextType.SENTENCE))
    tts = _TestTTSService()
    with pytest.warns(DeprecationWarning, match="`aggregation_type` is deprecated"):
        tts.add_text_transformer(_transform, aggregation_type="status")
    assert await _spoken(tts, *segments) == ["HOLD ON.", "Hello."]
    tts = _TestTTSService()
    with pytest.warns(DeprecationWarning, match="`aggregation_type` is deprecated"):
        tts.add_text_transformer(_transform, aggregation_type="status")
    with pytest.warns(DeprecationWarning, match="`aggregation_type` is deprecated"):
        tts.remove_text_transformer(_transform, aggregation_type="status")
    assert await _spoken(tts, *segments) == ["Hold on.", "Hello."]


@pytest.mark.parametrize("field", ["output_type", "text_type", "aggregated_by"])
def test_bot_output_message_carries_every_name(field):
    data = RTVI.BotOutputMessageData(text="Hello.", **{field: "status"})
    assert data.model_dump(exclude_none=True) == {
        "text": "Hello.",
        "output_type": "status",
        "text_type": "status",
        "aggregated_by": "status",
    }


@pytest.mark.parametrize(
    "module", ["pipecat.utils.text.base_text_aggregator", "pipecat.frames.frames"]
)
def test_aggregation_type_is_text_type(module):
    with pytest.warns(DeprecationWarning, match="`AggregationType` is deprecated"):
        aggregation_type = importlib.import_module(module).AggregationType
    assert aggregation_type is TextType
