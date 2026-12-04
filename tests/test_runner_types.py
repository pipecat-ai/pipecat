#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import dataclasses
import unittest
from dataclasses import dataclass

from pipecat.runner.types import (
    DailyRunnerArguments,
    LiveKitRunnerArguments,
    MOQRunnerArguments,
    RunnerArguments,
    SIPRunnerArguments,
    VonageRunnerArguments,
)


class TestAgentConfigField(unittest.TestCase):
    def test_defaults_to_none_and_keyword_only(self):
        fields = {f.name: f for f in dataclasses.fields(RunnerArguments)}
        self.assertTrue(fields["agent_config"].kw_only)
        self.assertIsNone(RunnerArguments().agent_config)
        self.assertEqual(RunnerArguments(agent_config="agent text").agent_config, "agent text")

    def test_positional_construction_unchanged(self):
        daily = DailyRunnerArguments("https://example.daily.co/room", "t")
        self.assertEqual((daily.room_url, daily.token), ("https://example.daily.co/room", "t"))

        vonage = VonageRunnerArguments("app", "vs", "t")
        self.assertEqual(
            (vonage.application_id, vonage.vonage_session_id, vonage.token), ("app", "vs", "t")
        )

        livekit = LiveKitRunnerArguments("room", "wss://lk.example.com", "t")
        self.assertEqual(
            (livekit.room_name, livekit.url, livekit.token), ("room", "wss://lk.example.com", "t")
        )

        sip = SIPRunnerArguments("1001", "sip.example.com", "secret", "tcp")
        self.assertEqual(
            (sip.user, sip.domain, sip.password, sip.transport),
            ("1001", "sip.example.com", "secret", "tcp"),
        )

        moq = MOQRunnerArguments("relay.example.com", 4443)
        self.assertEqual((moq.host, moq.port), ("relay.example.com", 4443))

        for args in (daily, vonage, livekit, sip, moq):
            with self.subTest(cls=type(args).__name__):
                self.assertIsNone(args.agent_config)

    def test_subclass_can_add_a_required_field(self):
        @dataclass
        class HostRunnerArguments(RunnerArguments):
            region: str

        args = HostRunnerArguments("us-west-2", body={"k": "v"}, session_id="s1")
        self.assertEqual(args.region, "us-west-2")
        self.assertEqual(args.body, {"k": "v"})
        self.assertEqual(args.session_id, "s1")
        self.assertIsNone(args.agent_config)


if __name__ == "__main__":
    unittest.main()
