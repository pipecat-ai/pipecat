#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import unittest
import warnings

import pipecat.processors.frameworks.rtvi.models as RTVI
from pipecat.frames.frames import (
    Frame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    TextFrame,
)
from pipecat.serializers.base_serializer import FrameSerializer


class _Serializer(FrameSerializer):
    """Minimal concrete serializer, so the base class behaviour can be tested."""

    async def serialize(self, frame: Frame) -> list[str | bytes]:
        return []

    async def deserialize(self, data: str | bytes) -> list[Frame]:
        return []


class _SinglePayloadSerializer(FrameSerializer):
    """A serializer that returns a single payload or frame, or None, instead of a list."""

    async def serialize(self, frame: Frame) -> str | bytes | None:
        if isinstance(frame, TextFrame):
            return frame.text
        return None

    async def deserialize(self, data: str | bytes) -> Frame | None:
        if data:
            return TextFrame(str(data))
        return None


class _ListSerializer(FrameSerializer):
    """A serializer that returns one payload, or one frame, per word."""

    async def serialize(self, frame: Frame) -> list[str | bytes]:
        if isinstance(frame, TextFrame):
            return frame.text.split()
        return []

    async def deserialize(self, data: str | bytes) -> list[Frame]:
        return [TextFrame(word) for word in str(data).split()]


class TestSerializeReturnsAList(unittest.IsolatedAsyncioTestCase):
    async def test_a_list_is_returned_as_is_without_a_warning(self):
        serializer = _ListSerializer()

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertEqual(
                await serializer.serialize(TextFrame("hello there")), ["hello", "there"]
            )
            self.assertEqual(await serializer.serialize(Frame()), [])

    async def test_a_single_payload_becomes_a_one_item_list(self):
        serializer = _SinglePayloadSerializer()

        with warnings.catch_warnings(record=True):
            self.assertEqual(await serializer.serialize(TextFrame("hello")), ["hello"])

    async def test_none_or_an_empty_payload_becomes_an_empty_list(self):
        serializer = _SinglePayloadSerializer()

        with warnings.catch_warnings(record=True):
            self.assertEqual(await serializer.serialize(Frame()), [])
            self.assertEqual(await serializer.serialize(TextFrame("")), [])

    async def test_a_single_payload_warns_once_per_class(self):
        class _OnceSerializer(_SinglePayloadSerializer):
            async def serialize(self, frame: Frame) -> str | bytes | None:
                return "payload"

        serializer = _OnceSerializer()

        with warnings.catch_warnings(record=True) as caught:
            for _ in range(3):
                self.assertEqual(await serializer.serialize(Frame()), ["payload"])

        deprecations = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        self.assertEqual(len(deprecations), 1)
        self.assertIn(
            "`_OnceSerializer.serialize() -> str | bytes | None`", str(deprecations[0].message)
        )


class TestDeserializeReturnsAList(unittest.IsolatedAsyncioTestCase):
    async def test_a_list_is_returned_as_is_without_a_warning(self):
        serializer = _ListSerializer()

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            frames = await serializer.deserialize("hello there")
            self.assertEqual([f.text for f in frames], ["hello", "there"])
            self.assertEqual(await serializer.deserialize(""), [])

    async def test_a_single_frame_becomes_a_one_item_list(self):
        serializer = _SinglePayloadSerializer()

        with warnings.catch_warnings(record=True):
            frames = await serializer.deserialize("hello")
        self.assertEqual([f.text for f in frames], ["hello"])

    async def test_none_becomes_an_empty_list(self):
        serializer = _SinglePayloadSerializer()

        with warnings.catch_warnings(record=True):
            self.assertEqual(await serializer.deserialize(""), [])

    async def test_a_single_frame_warns_once_per_class(self):
        class _OnceSerializer(_SinglePayloadSerializer):
            async def deserialize(self, data: str | bytes) -> Frame | None:
                return TextFrame("frame")

        serializer = _OnceSerializer()

        with warnings.catch_warnings(record=True) as caught:
            for _ in range(3):
                self.assertEqual(len(await serializer.deserialize("data")), 1)

        deprecations = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        self.assertEqual(len(deprecations), 1)
        self.assertIn(
            "`_OnceSerializer.deserialize() -> Frame | None`", str(deprecations[0].message)
        )


class TestArgumentsByName(unittest.IsolatedAsyncioTestCase):
    async def test_serialize_takes_frame_by_name(self):
        self.assertEqual(await _Serializer().serialize(frame=TextFrame("a")), [])
        self.assertEqual(await _ListSerializer().serialize(frame=TextFrame("a b")), ["a", "b"])

    async def test_deserialize_takes_data_by_name(self):
        self.assertEqual(await _Serializer().deserialize(data="a"), [])
        frames = await _ListSerializer().deserialize(data="a b")
        self.assertEqual([f.text for f in frames], ["a", "b"])


class TestShouldIgnoreFrame(unittest.TestCase):
    def setUp(self):
        self.serializer = _Serializer()

    def test_ignores_rtvi_message(self):
        """An RTVI-labelled transport message is ignored."""
        for frame_type in (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame):
            with self.subTest(frame_type=frame_type.__name__):
                frame = frame_type(message={"label": RTVI.MESSAGE_LABEL})
                self.assertTrue(self.serializer.should_ignore_frame(frame))

    def test_keeps_other_dict_message(self):
        """A transport message that isn't RTVI is kept."""
        frame = OutputTransportMessageFrame(message={"label": "something-else"})
        self.assertFalse(self.serializer.should_ignore_frame(frame))

    def test_keeps_non_message_frame(self):
        """A frame that isn't a transport message is kept."""
        self.assertFalse(self.serializer.should_ignore_frame(TextFrame(text="hello")))

    def test_non_dict_message_is_kept_and_does_not_raise(self):
        """`message` is typed `Any`, so a non-dict payload must not raise."""
        for payload in ([], ["a"], "str", 123, 1.5, True, None, (1, 2), object()):
            for frame_type in (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame):
                with self.subTest(payload=repr(payload), frame_type=frame_type.__name__):
                    frame = frame_type(message=payload)
                    self.assertFalse(self.serializer.should_ignore_frame(frame))

    def test_ignore_rtvi_messages_disabled(self):
        """With the filter off, RTVI messages are kept."""
        serializer = _Serializer(
            params=FrameSerializer.InputParams(ignore_rtvi_messages=False),
        )
        frame = OutputTransportMessageFrame(message={"label": RTVI.MESSAGE_LABEL})
        self.assertFalse(serializer.should_ignore_frame(frame))


if __name__ == "__main__":
    unittest.main()
