#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for `SmallWebRTCRequestHandler.handle_patch_request`.

Firefox emits an RFC 8840 end-of-candidates marker per media line: a real
`RTCIceCandidate` whose `.candidate` string is empty. `aiortc.sdp.candidate_from_sdp`
cannot parse an empty string, and aiortc's own `addIceCandidate` treats `None`
(not an empty-string candidate) as the end-of-candidates signal. These tests
confirm the handler forwards `None` for empty markers instead of erroring out
or silently dropping them.
"""

import asyncio
import unittest
from unittest.mock import AsyncMock, patch

import pytest

pytest.importorskip("aiortc")

from aiortc import RTCPeerConnection  # noqa: E402

from pipecat.transports.smallwebrtc.request_handler import (  # noqa: E402
    ConnectionMode,
    IceCandidate,
    SmallWebRTCPatchRequest,
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)

REAL_CANDIDATE_SDP = "candidate:0 1 UDP 2121990399 192.168.1.1 35628 typ host"


class TestHandlePatchRequest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.handler = SmallWebRTCRequestHandler()
        self.client = RTCPeerConnection()
        self.client.addTransceiver("audio", direction="sendrecv")
        await self.client.setLocalDescription(await self.client.createOffer())
        connections = []

        async def on_connection(connection):
            connections.append(connection)

        answer = await self.handler.handle_web_request(
            SmallWebRTCRequest(
                sdp=self.client.localDescription.sdp, type=self.client.localDescription.type
            ),
            on_connection,
        )
        assert answer
        self.pc_id = answer["pc_id"]
        (self.connection,) = connections

    async def asyncTearDown(self):
        await self.handler.close()
        await self.client.close()

    async def _patch(self, *candidates: IceCandidate) -> AsyncMock:
        """Send a patch request and return the candidates the peer connection was given."""
        with patch.object(self.connection.pc, "addIceCandidate", AsyncMock()) as add:
            await self.handler.handle_patch_request(
                SmallWebRTCPatchRequest(pc_id=self.pc_id, candidates=list(candidates))
            )
        return add

    async def test_empty_candidate_forwarded_as_none(self):
        """A single empty-string marker becomes a `None` candidate, not an error."""
        add = await self._patch(IceCandidate(candidate="", sdp_mid="0", sdp_mline_index=0))

        add.assert_awaited_once_with(None)

    async def test_mixed_real_and_empty_candidates_across_mids(self):
        """Real candidates parse normally; empty markers become `None`, matching
        Firefox's batch of real candidates followed by a per-mid end-of-candidates
        marker for audio (mid 0), video (mid 1), and data (mid 3).
        """
        add = await self._patch(
            IceCandidate(candidate=REAL_CANDIDATE_SDP, sdp_mid="0", sdp_mline_index=0),
            IceCandidate(candidate="", sdp_mid="0", sdp_mline_index=0),
            IceCandidate(candidate=REAL_CANDIDATE_SDP, sdp_mid="1", sdp_mline_index=1),
            IceCandidate(candidate="", sdp_mid="1", sdp_mline_index=1),
            IceCandidate(candidate="", sdp_mid="3", sdp_mline_index=3),
        )

        self.assertEqual(add.await_count, 5)
        calls = add.await_args_list

        for call, expected_mid, expected_mline in [
            (calls[0], "0", 0),
            (calls[2], "1", 1),
        ]:
            (candidate,) = call.args
            self.assertIsNotNone(candidate)
            self.assertEqual(candidate.sdpMid, expected_mid)
            self.assertEqual(candidate.sdpMLineIndex, expected_mline)

        for call in [calls[1], calls[3], calls[4]]:
            (candidate,) = call.args
            self.assertIsNone(candidate)

    async def test_restarted_connection_leaves_nothing_behind_when_closed(self):
        """In single mode, a new client can connect after a restarted one is gone."""
        handler = SmallWebRTCRequestHandler(connection_mode=ConnectionMode.SINGLE)
        self.addAsyncCleanup(handler.close)
        offer = self.client.localDescription
        connections = []

        async def on_connection(connection):
            connections.append(connection)

        async def request(**kwargs):
            return await handler.handle_web_request(
                SmallWebRTCRequest(sdp=offer.sdp, type=offer.type, **kwargs), on_connection
            )

        first = await request()
        await request(pc_id=first["pc_id"], restart_pc=True)
        closed = asyncio.Event()
        connections[0].add_event_handler("closed", lambda connection: closed.set())
        await connections[0].disconnect()
        await asyncio.wait_for(closed.wait(), 5)

        self.assertTrue(await request())
        self.assertEqual(len(connections), 2)

    async def test_restarted_connection_is_not_found_by_any_pc_id_when_closed(self):
        """In the default mode, no pc_id of a restarted connection outlives it."""
        from fastapi import HTTPException

        offer = self.client.localDescription
        restarted = await self.handler.handle_web_request(
            SmallWebRTCRequest(sdp=offer.sdp, type=offer.type, pc_id=self.pc_id, restart_pc=True),
            AsyncMock(),
        )
        assert restarted
        self.assertNotEqual(restarted["pc_id"], self.pc_id)
        closed = asyncio.Event()
        self.connection.add_event_handler("closed", lambda connection: closed.set())
        await self.connection.disconnect()
        await asyncio.wait_for(closed.wait(), 5)

        for pc_id in (self.pc_id, restarted["pc_id"]):
            with self.assertRaises(HTTPException) as raised:
                await self.handler.handle_patch_request(
                    SmallWebRTCPatchRequest(pc_id=pc_id, candidates=[])
                )
            self.assertEqual(raised.exception.status_code, 404)

    async def test_unknown_peer_connection_is_not_found(self):
        from fastapi import HTTPException

        with self.assertRaises(HTTPException) as raised:
            await self.handler.handle_patch_request(
                SmallWebRTCPatchRequest(pc_id="unknown", candidates=[])
            )
        self.assertEqual(raised.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()
