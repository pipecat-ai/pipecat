#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for pipecat.utils.security.ssrf.classify_url_reachability."""

import ipaddress
import socket
import unittest
from unittest.mock import AsyncMock, patch

from pipecat.utils.security.ssrf import classify_url_reachability


def _addr_info(*ips: str) -> list[tuple]:
    return [
        (socket.AF_INET6, socket.SOCK_STREAM, 6, "", (ip, 0, 0, 0))
        if ":" in ip
        else (socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 0))
        for ip in ips
    ]


class TestClassifyUrlReachability(unittest.IsolatedAsyncioTestCase):
    async def test_public_for_a_public_address(self):
        with patch(
            "asyncio.get_event_loop",
            return_value=AsyncMock(getaddrinfo=AsyncMock(return_value=_addr_info("8.8.8.8"))),
        ):
            self.assertEqual(
                await classify_url_reachability("https://example.com/doc.pdf"), "public"
            )

    async def test_blocked_for_loopback(self):
        with patch(
            "asyncio.get_event_loop",
            return_value=AsyncMock(getaddrinfo=AsyncMock(return_value=_addr_info("127.0.0.1"))),
        ):
            self.assertEqual(await classify_url_reachability("http://localhost/doc.pdf"), "blocked")

    async def test_blocked_for_cloud_metadata_link_local_address(self):
        with patch(
            "asyncio.get_event_loop",
            return_value=AsyncMock(
                getaddrinfo=AsyncMock(return_value=_addr_info("169.254.169.254"))
            ),
        ):
            self.assertEqual(
                await classify_url_reachability("http://169.254.169.254/latest/meta-data/"),
                "blocked",
            )

    async def test_blocked_for_private_rfc1918_address_with_no_allowed_networks(self):
        with patch(
            "asyncio.get_event_loop",
            return_value=AsyncMock(getaddrinfo=AsyncMock(return_value=_addr_info("10.0.0.5"))),
        ):
            self.assertEqual(await classify_url_reachability("http://10.0.0.5/internal"), "blocked")

    async def test_blocked_if_any_resolved_address_is_not_public(self):
        """A hostname resolving to a mix of public and private addresses is blocked."""
        with patch(
            "asyncio.get_event_loop",
            return_value=AsyncMock(
                getaddrinfo=AsyncMock(return_value=_addr_info("8.8.8.8", "127.0.0.1"))
            ),
        ):
            self.assertEqual(
                await classify_url_reachability("https://example.com/doc.pdf"), "blocked"
            )

    async def test_blocked_when_resolution_fails(self):
        with patch(
            "asyncio.get_event_loop",
            return_value=AsyncMock(getaddrinfo=AsyncMock(side_effect=OSError("no such host"))),
        ):
            self.assertEqual(
                await classify_url_reachability("https://does-not-resolve.invalid/doc.pdf"),
                "blocked",
            )

    async def test_blocked_for_url_without_a_host(self):
        self.assertEqual(await classify_url_reachability("not-a-url"), "blocked")

    async def test_allowed_for_private_address_within_an_allowed_network(self):
        with patch(
            "asyncio.get_event_loop",
            return_value=AsyncMock(getaddrinfo=AsyncMock(return_value=_addr_info("10.0.0.5"))),
        ):
            self.assertEqual(
                await classify_url_reachability(
                    "http://10.0.0.5/internal",
                    allowed_networks=[ipaddress.ip_network("10.0.0.0/8")],
                ),
                "allowed",
            )

    async def test_blocked_for_private_address_outside_the_allowed_networks(self):
        with patch(
            "asyncio.get_event_loop",
            return_value=AsyncMock(getaddrinfo=AsyncMock(return_value=_addr_info("192.168.1.5"))),
        ):
            self.assertEqual(
                await classify_url_reachability(
                    "http://192.168.1.5/internal",
                    allowed_networks=[ipaddress.ip_network("10.0.0.0/8")],
                ),
                "blocked",
            )

    async def test_allowed_networks_does_not_relax_loopback(self):
        """An allowed private network doesn't widen the loopback block."""
        with patch(
            "asyncio.get_event_loop",
            return_value=AsyncMock(getaddrinfo=AsyncMock(return_value=_addr_info("127.0.0.1"))),
        ):
            self.assertEqual(
                await classify_url_reachability(
                    "http://localhost/doc.pdf",
                    allowed_networks=[ipaddress.ip_network("10.0.0.0/8")],
                ),
                "blocked",
            )

    async def test_public_for_a_public_address_even_with_allowed_networks_set(self):
        """A public address still classifies as public, not merely allowed."""
        with patch(
            "asyncio.get_event_loop",
            return_value=AsyncMock(getaddrinfo=AsyncMock(return_value=_addr_info("8.8.8.8"))),
        ):
            self.assertEqual(
                await classify_url_reachability(
                    "https://example.com/doc.pdf",
                    allowed_networks=[ipaddress.ip_network("10.0.0.0/8")],
                ),
                "public",
            )

    async def test_public_for_a_global_unicast_ipv6_address(self):
        with patch(
            "asyncio.get_event_loop",
            return_value=AsyncMock(
                getaddrinfo=AsyncMock(return_value=_addr_info("2606:2800:220:1:248:1893:25c8:1946"))
            ),
        ):
            self.assertEqual(
                await classify_url_reachability("https://example.com/doc.pdf"), "public"
            )

    async def test_blocked_for_multicast_addresses(self):
        for ip in ("224.0.0.1", "224.0.0.251", "239.255.255.250", "ff02::1", "::ffff:224.0.0.1"):
            with (
                self.subTest(ip=ip),
                patch(
                    "asyncio.get_event_loop",
                    return_value=AsyncMock(getaddrinfo=AsyncMock(return_value=_addr_info(ip))),
                ),
            ):
                self.assertEqual(
                    await classify_url_reachability("https://example.com/doc.pdf"), "blocked"
                )

    async def test_blocked_for_nat64_well_known_prefix(self):
        for ip in ("64:ff9b::169.254.169.254", "64:ff9b::127.0.0.1", "64:ff9b::10.0.0.1"):
            with (
                self.subTest(ip=ip),
                patch(
                    "asyncio.get_event_loop",
                    return_value=AsyncMock(getaddrinfo=AsyncMock(return_value=_addr_info(ip))),
                ),
            ):
                self.assertEqual(
                    await classify_url_reachability("https://example.com/doc.pdf"), "blocked"
                )

    async def test_allowed_for_ipv4_mapped_ipv6_address_in_ipv4_allowed_network(self):
        with patch(
            "asyncio.get_event_loop",
            return_value=AsyncMock(
                getaddrinfo=AsyncMock(return_value=_addr_info("::ffff:10.0.0.5"))
            ),
        ):
            self.assertEqual(
                await classify_url_reachability(
                    "http://internal.local/doc.pdf",
                    allowed_networks=[ipaddress.ip_network("10.0.0.0/8")],
                ),
                "allowed",
            )

    async def test_blocked_for_ipv4_mapped_ipv6_loopback_with_allowed_networks(self):
        with patch(
            "asyncio.get_event_loop",
            return_value=AsyncMock(
                getaddrinfo=AsyncMock(return_value=_addr_info("::ffff:127.0.0.1"))
            ),
        ):
            self.assertEqual(
                await classify_url_reachability(
                    "http://internal.local/doc.pdf",
                    allowed_networks=[ipaddress.ip_network("10.0.0.0/8")],
                ),
                "blocked",
            )


class TestDefaultAllowedFileUrlNetworks(unittest.TestCase):
    def test_returns_empty_list_when_unset(self):
        import os

        from pipecat.utils.security.ssrf import default_allowed_file_url_networks

        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(default_allowed_file_url_networks(), [])

    def test_parses_comma_separated_cidr_list(self):
        import os

        from pipecat.utils.security.ssrf import default_allowed_file_url_networks

        env = {"PIPECAT_ALLOWED_FILE_URL_NETWORKS": "10.0.0.0/8, 192.168.0.0/16 ,"}
        with patch.dict(os.environ, env):
            self.assertEqual(default_allowed_file_url_networks(), ["10.0.0.0/8", "192.168.0.0/16"])


if __name__ == "__main__":
    unittest.main()
