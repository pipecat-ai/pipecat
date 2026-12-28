#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for TwilioFrameSerializer REST base-URL resolution (auto hang-up)."""

import unittest

from pipecat.serializers.twilio import TwilioFrameSerializer
from tests.twilio_serializer_helpers import hang_up

CREDS = dict(call_sid="CAyyyy", account_sid="ACxxxx", auth_token="token")
CALL_PATH = "/2010-04-01/Accounts/ACxxxx/Calls/CAyyyy.json"


async def _hang_up_url(**kwargs) -> str:
    request = await hang_up(TwilioFrameSerializer("MZstream", **CREDS, **kwargs))
    return request.url


class TestCallResourceURL(unittest.IsolatedAsyncioTestCase):
    async def test_default_host(self):
        # No base_url, no region/edge -> Twilio's default host (unchanged behavior).
        self.assertEqual(await _hang_up_url(), f"https://api.twilio.com{CALL_PATH}")

    async def test_region_edge_host(self):
        self.assertEqual(
            await _hang_up_url(region="au1", edge="sydney"),
            f"https://api.sydney.au1.twilio.com{CALL_PATH}",
        )

    async def test_base_url_override(self):
        # base_url targets a Twilio-API-compatible backend; region/edge ignored.
        self.assertEqual(
            await _hang_up_url(base_url="https://api.example.test", region="au1", edge="sydney"),
            f"https://api.example.test{CALL_PATH}",
        )

    async def test_base_url_trailing_slash_normalized(self):
        self.assertEqual(
            await _hang_up_url(base_url="https://api.example.test/"),
            f"https://api.example.test{CALL_PATH}",
        )


class TestConstructorRegionEdgeValidation(unittest.IsolatedAsyncioTestCase):
    def test_partial_region_edge_rejected_without_base_url(self):
        # FQDN host is derived from region/edge, so a lone region is rejected.
        with self.assertRaises(ValueError):
            TwilioFrameSerializer("MZstream", region="au1", **CREDS)

    async def test_partial_region_edge_allowed_with_base_url(self):
        # base_url is used verbatim and ignores region/edge, so the pairing
        # requirement does not apply.
        self.assertEqual(
            await _hang_up_url(base_url="https://api.example.test", region="au1"),
            f"https://api.example.test{CALL_PATH}",
        )


if __name__ == "__main__":
    unittest.main()
