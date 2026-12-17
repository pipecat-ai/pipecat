#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for resolving a session-start bot URL into a WebSocket session."""

import unittest
from unittest import mock

from aiohttp import web
from aiohttp.test_utils import TestServer

from pipecat.evals.start_url import EvalStartError, is_start_url, start_session


class TestIsStartUrl(unittest.TestCase):
    def test_http_and_https_are_start_urls(self):
        self.assertTrue(is_start_url("https://api.pipecat.daily.co/v1/public/my-agent/start"))
        self.assertTrue(is_start_url("http://localhost:9000/start"))

    def test_websocket_urls_are_not(self):
        self.assertFalse(is_start_url("ws://localhost:7860/ws"))
        self.assertFalse(is_start_url("wss://host/ws"))


class TestStartSession(unittest.IsolatedAsyncioTestCase):
    """start_session POSTs the key and returns the session's wsUrl and token header."""

    async def _serve(self, handler) -> TestServer:
        app = web.Application()
        app.router.add_post("/start", handler)
        server = TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        return server

    async def test_resolves_ws_url_and_token(self):
        seen = {}

        async def handler(request):
            seen["authorization"] = request.headers.get("Authorization")
            seen["body"] = await request.json()
            return web.json_response({"wsUrl": "wss://host/ws/generic/a.b", "token": "tok"})

        server = await self._serve(handler)
        url, headers = await start_session(f"{server.make_url('/start')}", api_key="pk_123")
        self.assertEqual(url, "wss://host/ws/generic/a.b")
        self.assertEqual(headers, {"Authorization": "Bearer tok"})
        self.assertEqual(seen["authorization"], "Bearer pk_123")
        self.assertEqual(seen["body"], {"transport": "websocket"})

    async def test_a_body_rides_the_start_request(self):
        seen = {}

        async def handler(request):
            seen["body"] = await request.json()
            return web.json_response({"wsUrl": "wss://host/ws"})

        server = await self._serve(handler)
        await start_session(
            f"{server.make_url('/start')}", api_key="pk_123", body={"prompt": "prompts/v1.md"}
        )
        self.assertEqual(
            seen["body"],
            {"transport": "websocket", "body": {"prompt": "prompts/v1.md"}},
        )

    async def test_a_tokenless_response_sends_no_headers(self):
        async def handler(request):
            return web.json_response({"wsUrl": "wss://host/ws"})

        server = await self._serve(handler)
        _url, headers = await start_session(f"{server.make_url('/start')}", api_key="pk_123")
        self.assertEqual(headers, {})

    async def test_an_error_response_carries_status_and_detail(self):
        async def handler(request):
            return web.json_response({"error": "at capacity"}, status=429)

        server = await self._serve(handler)
        with self.assertRaisesRegex(EvalStartError, "429.*at capacity"):
            await start_session(f"{server.make_url('/start')}", api_key="pk_123")

    async def test_a_response_without_ws_url_is_refused(self):
        async def handler(request):
            return web.json_response({"token": "tok"})

        server = await self._serve(handler)
        with self.assertRaisesRegex(EvalStartError, "without a wsUrl"):
            await start_session(f"{server.make_url('/start')}", api_key="pk_123")

    async def test_the_key_falls_back_to_the_environment(self):
        seen = {}

        async def handler(request):
            seen["authorization"] = request.headers.get("Authorization")
            return web.json_response({"wsUrl": "wss://host/ws", "token": "tok"})

        server = await self._serve(handler)
        with mock.patch.dict("os.environ", {"PIPECAT_PUBLIC_KEY": "pk_env"}):
            url, _headers = await start_session(f"{server.make_url('/start')}")
        self.assertEqual(url, "wss://host/ws")
        self.assertEqual(seen["authorization"], "Bearer pk_env")

    async def test_no_key_anywhere_is_refused(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(EvalStartError, "PIPECAT_PUBLIC_KEY"):
                await start_session("https://host/start")

    async def test_a_remote_http_url_is_refused(self):
        with self.assertRaisesRegex(EvalStartError, "cleartext.*https://"):
            await start_session("http://host/start", api_key="pk_123")

    async def test_an_invalid_json_response_is_an_eval_start_error(self):
        async def handler(request):
            return web.Response(text="<html>gateway error</html>")

        server = await self._serve(handler)
        with self.assertRaisesRegex(EvalStartError, "invalid JSON"):
            await start_session(f"{server.make_url('/start')}", api_key="pk_123")

    async def test_a_token_over_a_remote_ws_url_is_refused(self):
        async def handler(request):
            return web.json_response({"wsUrl": "ws://host/ws", "token": "tok"})

        server = await self._serve(handler)
        with self.assertRaisesRegex(EvalStartError, "wss://"):
            await start_session(f"{server.make_url('/start')}", api_key="pk_123")

    async def test_a_token_over_a_local_ws_url_is_fine(self):
        async def handler(request):
            return web.json_response({"wsUrl": "ws://localhost:7860/ws", "token": "tok"})

        server = await self._serve(handler)
        url, headers = await start_session(f"{server.make_url('/start')}", api_key="pk_123")
        self.assertEqual(url, "ws://localhost:7860/ws")
        self.assertEqual(headers, {"Authorization": "Bearer tok"})


if __name__ == "__main__":
    unittest.main()
