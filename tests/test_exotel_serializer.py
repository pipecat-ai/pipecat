#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for ExotelFrameSerializer wire format."""

import json
import unittest

from pipecat.audio.dtmf.types import KeypadEntry
from pipecat.frames.frames import (
    InputDTMFFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    TTSStartedFrame,
)
from pipecat.serializers.exotel import ExotelFrameSerializer
from tests.frame_processor_helpers import frame_processor_setup

STREAM_SID = "stream123"
SAMPLE_RATE = 8000


class TestExotelSerializeWireFormat(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.serializer = ExotelFrameSerializer(stream_sid=STREAM_SID, call_sid="call123")
        await self.serializer.setup(
            frame_processor_setup(
                audio_in_sample_rate=SAMPLE_RATE, audio_out_sample_rate=SAMPLE_RATE
            )
        )

    async def test_media_event(self):
        frame = OutputAudioRawFrame(
            audio=b"\x00\x00" * 160, sample_rate=SAMPLE_RATE, num_channels=1
        )
        [payload] = await self.serializer.serialize(frame)
        message = json.loads(payload)
        self.assertEqual(message["event"], "media")
        self.assertEqual(message["stream_sid"], STREAM_SID)
        self.assertIn("payload", message["media"])

    async def test_clear_event(self):
        [payload] = await self.serializer.serialize(InterruptionFrame())
        message = json.loads(payload)
        self.assertEqual(message, {"event": "clear", "stream_sid": STREAM_SID})

    async def test_output_transport_message_frame_is_passed_through(self):
        payload = {"foo": "bar"}
        [result] = await self.serializer.serialize(OutputTransportMessageFrame(message=payload))
        self.assertEqual(json.loads(result), payload)

    async def test_output_transport_message_urgent_frame_is_passed_through(self):
        payload = {"foo": "urgent"}
        [result] = await self.serializer.serialize(
            OutputTransportMessageUrgentFrame(message=payload)
        )
        self.assertEqual(json.loads(result), payload)

    async def test_rtvi_messages_are_ignored_by_default(self):
        frame = OutputTransportMessageFrame(message={"label": "rtvi-ai", "type": "bot-ready"})
        self.assertEqual(await self.serializer.serialize(frame), [])

    async def test_rtvi_messages_are_forwarded_when_enabled(self):
        serializer = ExotelFrameSerializer(
            stream_sid=STREAM_SID,
            params=ExotelFrameSerializer.InputParams(ignore_rtvi_messages=False),
        )
        await serializer.setup(
            frame_processor_setup(
                audio_in_sample_rate=SAMPLE_RATE, audio_out_sample_rate=SAMPLE_RATE
            )
        )
        payload = {"label": "rtvi-ai", "type": "bot-ready"}
        [result] = await serializer.serialize(OutputTransportMessageFrame(message=payload))
        self.assertEqual(json.loads(result), payload)

    async def test_unhandled_frame_returns_empty_list(self):
        self.assertEqual(await self.serializer.serialize(TTSStartedFrame()), [])


class TestExotelDeserialize(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.serializer = ExotelFrameSerializer(stream_sid=STREAM_SID)
        await self.serializer.setup(
            frame_processor_setup(
                audio_in_sample_rate=SAMPLE_RATE, audio_out_sample_rate=SAMPLE_RATE
            )
        )

    async def test_media_round_trip(self):
        audio = b"\x01\x02" * 160
        [outbound] = await self.serializer.serialize(
            OutputAudioRawFrame(audio=audio, sample_rate=SAMPLE_RATE, num_channels=1)
        )
        [frame] = await self.serializer.deserialize(outbound)
        self.assertEqual(frame.audio, audio)
        self.assertEqual(frame.sample_rate, SAMPLE_RATE)

    async def test_malformed_json_is_ignored_not_raised(self):
        self.assertEqual(await self.serializer.deserialize("not json"), [])

    async def test_media_event_missing_payload_is_ignored_not_raised(self):
        self.assertEqual(
            await self.serializer.deserialize(json.dumps({"event": "media", "media": {}})), []
        )

    async def test_every_keypad_entry_is_recognised(self):
        for digit in "0123456789*#":
            with self.subTest(digit=digit):
                [frame] = await self.serializer.deserialize(
                    json.dumps(
                        {
                            "event": "dtmf",
                            "stream_sid": STREAM_SID,
                            "dtmf": {"digit": digit, "duration": "160"},
                        }
                    )
                )
                self.assertIsInstance(frame, InputDTMFFrame)
                self.assertEqual(frame.button, KeypadEntry(digit))

    async def test_invalid_dtmf_digit_is_ignored_not_raised(self):
        for digit in ("A", ""):
            with self.subTest(digit=digit):
                self.assertEqual(
                    await self.serializer.deserialize(
                        json.dumps({"event": "dtmf", "dtmf": {"digit": digit}})
                    ),
                    [],
                )

    async def test_dtmf_event_missing_digit_is_ignored_not_raised(self):
        for message in ({"event": "dtmf"}, {"event": "dtmf", "dtmf": {}}):
            with self.subTest(message=message):
                self.assertEqual(await self.serializer.deserialize(json.dumps(message)), [])

    async def test_media_event_with_non_object_media_is_ignored_not_raised(self):
        self.assertEqual(
            await self.serializer.deserialize(json.dumps({"event": "media", "media": "oops"})), []
        )

    async def test_media_event_with_invalid_base64_is_ignored_not_raised(self):
        self.assertEqual(
            await self.serializer.deserialize(
                json.dumps({"event": "media", "media": {"payload": "not_base64!"}})
            ),
            [],
        )

    async def test_media_event_with_non_string_payload_is_ignored_not_raised(self):
        self.assertEqual(
            await self.serializer.deserialize(
                json.dumps({"event": "media", "media": {"payload": 123}})
            ),
            [],
        )

    async def test_dtmf_event_with_non_object_dtmf_is_ignored_not_raised(self):
        self.assertEqual(
            await self.serializer.deserialize(json.dumps({"event": "dtmf", "dtmf": "oops"})), []
        )


if __name__ == "__main__":
    unittest.main()
