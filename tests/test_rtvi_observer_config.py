#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for dynamic RTVIObserver reconfiguration via RTVIConfigureObserverFrame."""

import unittest
from unittest.mock import AsyncMock

from pipecat.frames.frames import (
    FunctionCallResultFrame,
    LLMMarkerFrame,
    LLMMarkerResponseFrame,
    VADUserStartedSpeakingFrame,
)
from pipecat.observers.base_observer import FramePushed
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi.frames import RTVIConfigureObserverFrame
from pipecat.processors.frameworks.rtvi.observer import (
    RTVIFunctionCallReportLevel,
    RTVIObserver,
    RTVIObserverParams,
)


class _RecordingObserver(RTVIObserver):
    """An RTVIObserver that records the messages it sends."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.sent = []

    async def send_rtvi_message(self, model, exclude_none: bool = True):
        self.sent.append(model)

    async def push(self, frame):
        """Show the observer a frame pushed in the pipeline."""
        source = FrameProcessor()
        await self.on_push_frame(
            FramePushed(
                source=source,
                destination=source,
                frame=frame,
                direction=FrameDirection.DOWNSTREAM,
                timestamp=0,
            )
        )

    async def reported_call(self) -> tuple[str | None, object]:
        """The function name and result a finished get_weather call is reported with."""
        self.sent.clear()
        await self.push(
            FunctionCallResultFrame(
                function_name="get_weather", tool_call_id="call_1", arguments={}, result="62"
            )
        )
        (message,) = self.sent
        return message.data.function_name, message.data.result

    async def sent_types(self, frame) -> list[str]:
        """The types of the messages the observer sends for a frame."""
        self.sent.clear()
        await self.push(frame)
        return [m.type for m in self.sent]


class TestRTVIConfigureObserver(unittest.IsolatedAsyncioTestCase):
    async def test_raises_report_level_at_runtime(self):
        # Agents default to the secure NONE; a config frame elevates it live.
        observer = _RecordingObserver(params=RTVIObserverParams())
        self.assertEqual(await observer.reported_call(), (None, None))
        await observer.push(
            RTVIConfigureObserverFrame(
                function_call_report_level={"*": RTVIFunctionCallReportLevel.FULL}
            )
        )
        self.assertEqual(await observer.reported_call(), ("get_weather", "62"))

    async def test_none_field_leaves_config_unchanged(self):
        observer = _RecordingObserver(
            params=RTVIObserverParams(
                function_call_report_level={"*": RTVIFunctionCallReportLevel.NAME}
            )
        )
        await observer.push(RTVIConfigureObserverFrame(function_call_report_level=None))
        self.assertEqual(await observer.reported_call(), ("get_weather", None))

    async def test_enables_vad_user_speaking_at_runtime(self):
        # Off by default; a config frame enables raw VAD speaking events live.
        observer = _RecordingObserver(params=RTVIObserverParams())
        self.assertEqual(await observer.sent_types(VADUserStartedSpeakingFrame()), [])
        await observer.push(RTVIConfigureObserverFrame(vad_user_speaking_enabled=True))
        self.assertEqual(
            await observer.sent_types(VADUserStartedSpeakingFrame()),
            ["vad-user-started-speaking"],
        )
        # A None field leaves it unchanged.
        await observer.push(RTVIConfigureObserverFrame(vad_user_speaking_enabled=None))
        self.assertEqual(
            await observer.sent_types(VADUserStartedSpeakingFrame()),
            ["vad-user-started-speaking"],
        )

    async def test_enables_llm_markers_at_runtime(self):
        # Off by default; a config frame enables the LLM's sideband markers live.
        observer = _RecordingObserver(params=RTVIObserverParams())
        marker = LLMMarkerResponseFrame(raw="● Hi", marker="●")
        self.assertEqual(await observer.sent_types(marker), [])
        await observer.push(RTVIConfigureObserverFrame(bot_llm_marker_enabled=True))
        self.assertEqual(await observer.sent_types(marker), ["bot-llm-marker"])
        await observer.push(RTVIConfigureObserverFrame(bot_llm_marker_enabled=None))
        self.assertEqual(await observer.sent_types(marker), ["bot-llm-marker"])

    async def test_config_leaves_the_callers_params_alone(self):
        # Sessions sharing one params object each get their own settings.
        params = RTVIObserverParams()
        observer = _RecordingObserver(params=params)
        await observer.push(
            RTVIConfigureObserverFrame(vad_user_speaking_enabled=True, bot_llm_marker_enabled=True)
        )
        self.assertEqual(
            await observer.sent_types(VADUserStartedSpeakingFrame()),
            ["vad-user-started-speaking"],
        )
        self.assertFalse(params.vad_user_speaking_enabled)
        self.assertFalse(params.bot_llm_marker_enabled)
        other = _RecordingObserver(params=params)
        self.assertEqual(await other.sent_types(VADUserStartedSpeakingFrame()), [])


class TestRTVIObserverLLMMarkers(unittest.IsolatedAsyncioTestCase):
    async def _push(self, observer: RTVIObserver, frame) -> list:
        sent = []
        observer.send_rtvi_message = AsyncMock(side_effect=lambda m: sent.append(m))
        source = FrameProcessor()
        await observer.on_push_frame(
            FramePushed(
                source=source,
                destination=source,
                frame=frame,
                direction=FrameDirection.DOWNSTREAM,
                timestamp=0,
            )
        )
        return sent

    async def test_markers_are_not_sent_by_default(self):
        observer = RTVIObserver(params=RTVIObserverParams())
        sent = await self._push(observer, LLMMarkerResponseFrame(raw="● Hi", marker="●"))
        self.assertEqual(sent, [])

    async def test_marker_is_sent_when_enabled(self):
        observer = RTVIObserver(params=RTVIObserverParams(bot_llm_marker_enabled=True))
        frame = LLMMarkerResponseFrame(
            raw="● Hi there", marker="●", kind="complete", markers=["●", "◐", "○"]
        )
        sent = await self._push(observer, frame)
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0].type, "bot-llm-marker")
        self.assertEqual(sent[0].data.text, "●")
        self.assertEqual(sent[0].data.kind, "complete")
        self.assertEqual(sent[0].data.raw, "● Hi there")
        self.assertEqual(sent[0].data.markers, ["●", "◐", "○"])

    async def test_a_response_without_a_marker_is_reported_too(self):
        observer = RTVIObserver(params=RTVIObserverParams(bot_llm_marker_enabled=True))
        sent = await self._push(observer, LLMMarkerResponseFrame(raw="Hi there"))
        self.assertEqual((sent[0].data.text, sent[0].data.kind), ("", None))

    async def test_the_marker_frame_itself_is_not_sent(self):
        # The context aggregator's marker frame is not the report; the report
        # comes once per response, when it ends.
        observer = RTVIObserver(params=RTVIObserverParams(bot_llm_marker_enabled=True))
        sent = await self._push(observer, LLMMarkerFrame(marker="●"))
        self.assertEqual(sent, [])


if __name__ == "__main__":
    unittest.main()
