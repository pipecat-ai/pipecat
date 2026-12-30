#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for TelnyxFrameSerializer.

serialize() passes OutputTransportMessageFrame/OutputTransportMessageUrgentFrame
through to the wire, like the other telephony serializers. deserialize() ignores
malformed JSON and messages missing expected fields rather than raising, since
the transport's receive loop ends the call on any exception.
"""

import json
import unittest

from pipecat.frames.frames import OutputTransportMessageFrame, OutputTransportMessageUrgentFrame
from pipecat.serializers.telnyx import TelnyxFrameSerializer
from tests.frame_processor_helpers import frame_processor_setup

STREAM_ID = "stream123"
SAMPLE_RATE = 8000


class TestTelnyxOutputTransportMessagePassthrough(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.serializer = TelnyxFrameSerializer(
            stream_id=STREAM_ID,
            outbound_encoding="PCMU",
            inbound_encoding="PCMU",
            params=TelnyxFrameSerializer.InputParams(auto_hang_up=False),
        )
        await self.serializer.setup(
            frame_processor_setup(
                audio_in_sample_rate=SAMPLE_RATE, audio_out_sample_rate=SAMPLE_RATE
            )
        )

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


class TestTelnyxDeserializeRobustness(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.serializer = TelnyxFrameSerializer(
            stream_id=STREAM_ID,
            outbound_encoding="PCMU",
            inbound_encoding="PCMU",
            params=TelnyxFrameSerializer.InputParams(auto_hang_up=False),
        )
        await self.serializer.setup(
            frame_processor_setup(
                audio_in_sample_rate=SAMPLE_RATE, audio_out_sample_rate=SAMPLE_RATE
            )
        )

    async def test_malformed_json_is_ignored_not_raised(self):
        self.assertEqual(await self.serializer.deserialize("not json"), [])

    async def test_media_event_missing_payload_is_ignored_not_raised(self):
        self.assertEqual(
            await self.serializer.deserialize(json.dumps({"event": "media", "media": {}})), []
        )

    async def test_message_missing_event_key_is_ignored_not_raised(self):
        self.assertEqual(await self.serializer.deserialize(json.dumps({"foo": "bar"})), [])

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
