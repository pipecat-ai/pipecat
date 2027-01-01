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

import base64
import json
import unittest

from pipecat.frames.frames import (
    OutputAudioRawFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
)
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


class TestTelnyxSharedParams(unittest.IsolatedAsyncioTestCase):
    async def test_calls_sharing_params_keep_their_own_encoding(self):
        params = TelnyxFrameSerializer.InputParams(auto_hang_up=False)
        ulaw_call, _ = [
            TelnyxFrameSerializer(
                stream_id=STREAM_ID,
                outbound_encoding=encoding,
                inbound_encoding=encoding,
                params=params,
            )
            for encoding in ("PCMU", "PCMA")
        ]
        await ulaw_call.setup(frame_processor_setup(audio_in_sample_rate=SAMPLE_RATE))
        # Silence, which the two encodings write as different bytes.
        pcm = b"\x00\x00" * 160
        media = {"payload": base64.b64encode(b"\xff" * 160).decode()}

        [received] = await ulaw_call.deserialize(json.dumps({"event": "media", "media": media}))
        [sent] = await ulaw_call.serialize(
            OutputAudioRawFrame(audio=pcm, sample_rate=SAMPLE_RATE, num_channels=1)
        )

        self.assertEqual(received.audio, pcm)
        self.assertEqual(json.loads(sent)["media"], media)


if __name__ == "__main__":
    unittest.main()
