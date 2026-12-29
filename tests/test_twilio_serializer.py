#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for TwilioFrameSerializer.

deserialize() ignores malformed JSON and messages missing expected fields
rather than raising, since the transport's receive loop ends the call on any
exception. With auto_hang_up enabled, the constructor requires exactly one
credential type: auth_token or the api_key_sid + api_key_secret pair. The
hang-up request authenticates with the matching Basic Auth pair, while
account_sid stays in the URL.
"""

import json
import unittest

from pipecat.frames.frames import CancelFrame, EndFrame
from pipecat.serializers.twilio import TwilioFrameSerializer
from tests.frame_processor_helpers import frame_processor_setup
from tests.twilio_serializer_helpers import FakeTwilioAPI, hang_up

STREAM_SID = "stream123"
SAMPLE_RATE = 8000

CALL_SID = "CAyyyy"
ACCOUNT_SID = "ACxxxx"
AUTH_TOKEN = "Auth_token"
API_KEY_SID = "SKxxxx"
API_KEY_SECRET = "secret"
BASE_URL = "https://api.example.test"
CREDS = dict(call_sid=CALL_SID, account_sid=ACCOUNT_SID)


class TestTwilioDeserializeRobustness(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.serializer = TwilioFrameSerializer(
            stream_sid=STREAM_SID, params=TwilioFrameSerializer.InputParams(auto_hang_up=False)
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


class TestConstructorCredentialValidation(unittest.TestCase):
    def test_api_key_sid_without_secret_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing: api_key_secret"):
            TwilioFrameSerializer(STREAM_SID, api_key_sid=API_KEY_SID, **CREDS)

    def test_api_key_secret_without_sid_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing: api_key_sid"):
            TwilioFrameSerializer(STREAM_SID, api_key_secret=API_KEY_SECRET, **CREDS)

    def test_auth_token_with_any_api_key_part_is_rejected(self):
        for name, key_part in (
            ("sid_only", {"api_key_sid": API_KEY_SID}),
            ("secret_only", {"api_key_secret": API_KEY_SECRET}),
            ("full_pair", {"api_key_sid": API_KEY_SID, "api_key_secret": API_KEY_SECRET}),
        ):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "not both"):
                    TwilioFrameSerializer(STREAM_SID, auth_token=AUTH_TOKEN, **key_part, **CREDS)

    def test_no_credentials_is_rejected(self):
        with self.assertRaisesRegex(
            ValueError, r"missing required parameters: auth_token or api_key_sid \+ api_key_secret"
        ):
            TwilioFrameSerializer(STREAM_SID, **CREDS)


class TestHangUpBasicAuth(unittest.IsolatedAsyncioTestCase):
    async def test_basic_auth_with_auth_token(self):
        serializer = TwilioFrameSerializer(STREAM_SID, auth_token=AUTH_TOKEN, **CREDS)

        request = await hang_up(serializer)

        self.assertEqual(
            request.url,
            f"https://api.twilio.com/2010-04-01/Accounts/{ACCOUNT_SID}/Calls/{CALL_SID}.json",
        )
        self.assertEqual((request.auth.login, request.auth.password), (ACCOUNT_SID, AUTH_TOKEN))
        self.assertEqual(request.data, {"Status": "completed"})

    async def test_basic_auth_with_api_key(self):
        for name, token_part in (
            ("token_omitted", {}),
            ("empty_token", {"auth_token": ""}),
        ):
            with self.subTest(name=name):
                serializer = TwilioFrameSerializer(
                    STREAM_SID,
                    api_key_sid=API_KEY_SID,
                    api_key_secret=API_KEY_SECRET,
                    **token_part,
                    **CREDS,
                )

                request = await hang_up(serializer)

                self.assertEqual(
                    request.url,
                    f"https://api.twilio.com/2010-04-01/Accounts/{ACCOUNT_SID}/Calls/{CALL_SID}.json",
                )
                self.assertEqual(
                    (request.auth.login, request.auth.password), (API_KEY_SID, API_KEY_SECRET)
                )
                self.assertEqual(request.data, {"Status": "completed"})

    async def test_base_url_working_with_api_key(self):
        serializer = TwilioFrameSerializer(
            STREAM_SID,
            api_key_sid=API_KEY_SID,
            api_key_secret=API_KEY_SECRET,
            base_url=BASE_URL,
            **CREDS,
        )

        request = await hang_up(serializer)

        self.assertEqual(
            request.url, f"{BASE_URL}/2010-04-01/Accounts/{ACCOUNT_SID}/Calls/{CALL_SID}.json"
        )
        self.assertEqual((request.auth.login, request.auth.password), (API_KEY_SID, API_KEY_SECRET))

    async def test_call_is_hung_up_once(self):
        serializer = TwilioFrameSerializer(STREAM_SID, auth_token=AUTH_TOKEN, **CREDS)

        with FakeTwilioAPI().patching() as api:
            self.assertEqual(await serializer.serialize(EndFrame()), [])
            self.assertEqual(await serializer.serialize(CancelFrame()), [])

        self.assertEqual(len(api.requests), 1)

    async def test_call_is_hung_up_on_cancel(self):
        serializer = TwilioFrameSerializer(STREAM_SID, auth_token=AUTH_TOKEN, **CREDS)

        with FakeTwilioAPI().patching() as api:
            self.assertEqual(await serializer.serialize(CancelFrame()), [])

        self.assertEqual(len(api.requests), 1)

    async def test_call_is_not_hung_up_without_auto_hang_up(self):
        serializer = TwilioFrameSerializer(
            STREAM_SID,
            auth_token=AUTH_TOKEN,
            params=TwilioFrameSerializer.InputParams(auto_hang_up=False),
            **CREDS,
        )

        with FakeTwilioAPI().patching() as api:
            self.assertEqual(await serializer.serialize(EndFrame()), [])

        self.assertEqual(api.requests, [])


if __name__ == "__main__":
    unittest.main()
