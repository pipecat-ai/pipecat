#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import argparse
import asyncio
import io
import os
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel
from starlette.testclient import WebSocketDisconnect

from pipecat.runner.run import (
    _extract_ws_token,
    _generate_ws_token,
    _parse_ice_servers,
    _print_startup_message,
    _resolve_file_storage,
    _run_telephony_bot,
    _setup_daily_routes,
    _setup_file_uploads_routes,
    _setup_sip_routes,
    _setup_telephony_routes,
    _setup_unified_start_route,
    _setup_webrtc_routes,
    _setup_websocket_routes,
    _transport_route_dependencies,
    _transport_routes_enabled,
    _verify_and_consume_ws_token,
)

try:
    import jwt as _jwt  # noqa: F401
    from livekit import api as _livekit_api  # noqa: F401

    LIVEKIT_AVAILABLE = True
except ImportError:
    LIVEKIT_AVAILABLE = False


def _fake_smallwebrtc_modules(handler_kwargs: list | None = None) -> dict:
    """Build stand-in smallwebrtc modules so WebRTC routes can be set up without aiortc.

    Args:
        handler_kwargs: Optional list that collects the keyword arguments each
            ``SmallWebRTCRequestHandler`` is constructed with.

    Returns:
        Module map suitable for ``patch.dict(sys.modules, ...)``.
    """
    connection_module = types.ModuleType("pipecat.transports.smallwebrtc.connection")
    connection_module.SmallWebRTCConnection = MagicMock()

    @dataclass
    class IceServer:
        urls: str | list[str]
        username: str | None = None
        credential: str | None = None

    connection_module.IceServer = IceServer

    request_handler_module = types.ModuleType("pipecat.transports.smallwebrtc.request_handler")

    class IceCandidate(BaseModel):
        candidate: str
        sdp_mid: str
        sdp_mline_index: int

    class SmallWebRTCPatchRequest(BaseModel):
        pc_id: str
        candidates: list[IceCandidate] = []

    class SmallWebRTCRequest(BaseModel):
        sdp: str
        type: str
        pc_id: str | None = None
        restart_pc: bool | None = None
        request_data: dict | None = None

    class SmallWebRTCRequestHandler:
        def __init__(self, *args, **kwargs):
            if handler_kwargs is not None:
                handler_kwargs.append(kwargs)

        async def close(self):
            pass

    request_handler_module.IceCandidate = IceCandidate
    request_handler_module.SmallWebRTCPatchRequest = SmallWebRTCPatchRequest
    request_handler_module.SmallWebRTCRequest = SmallWebRTCRequest
    request_handler_module.SmallWebRTCRequestHandler = SmallWebRTCRequestHandler

    return {
        "pipecat.transports.smallwebrtc.connection": connection_module,
        "pipecat.transports.smallwebrtc.request_handler": request_handler_module,
    }


class TestRunnerRun(unittest.TestCase):
    def _capture_startup_message(self, args: argparse.Namespace) -> str:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            _print_startup_message(args)
        return buffer.getvalue()

    def test_transport_route_dependencies_maps_transports_to_modules(self):
        self.assertEqual(_transport_route_dependencies("daily"), ("daily",))
        self.assertEqual(_transport_route_dependencies("webrtc"), ("aiortc",))
        self.assertEqual(_transport_route_dependencies("websocket"), ("fastapi", "websockets"))
        self.assertEqual(_transport_route_dependencies("telephony"), ("fastapi", "websockets"))
        self.assertEqual(_transport_route_dependencies("twilio"), ("fastapi", "websockets"))
        self.assertEqual(_transport_route_dependencies("telnyx"), ("fastapi", "websockets"))
        self.assertEqual(_transport_route_dependencies("plivo"), ("fastapi", "websockets"))
        self.assertEqual(_transport_route_dependencies("exotel"), ("fastapi", "websockets"))
        self.assertEqual(_transport_route_dependencies("vonage"), ())
        self.assertEqual(_transport_route_dependencies("livekit"), ("livekit.api",))

    def test_transport_routes_enabled_maps_transports_to_dependency_checks(self):
        def module_available(module: str) -> bool:
            return module in {"fastapi", "websockets"}

        with patch("pipecat.runner.run._is_module_available", side_effect=module_available):
            self.assertFalse(_transport_routes_enabled("daily"))
            self.assertFalse(_transport_routes_enabled("webrtc"))
            self.assertTrue(_transport_routes_enabled("websocket"))
            self.assertTrue(_transport_routes_enabled("telephony"))
            self.assertTrue(_transport_routes_enabled("twilio"))
            self.assertTrue(_transport_routes_enabled("vonage"))

    def test_setup_webrtc_routes_skips_when_aiortc_is_missing(self):
        """WebRTC routes should be optional when the webrtc extra is not installed."""
        app = FastAPI()
        args = argparse.Namespace(
            downloads_folder=None, esp32=False, host="localhost", ice_servers=[]
        )

        with (
            patch("pipecat.runner.run._transport_routes_enabled", return_value=False),
            patch("pipecat.runner.run.logger") as logger,
        ):
            _setup_webrtc_routes(app, args, {})

        paths = {route.path for route in app.routes}
        self.assertNotIn("/api/offer", paths)
        logger.info.assert_not_called()

    def test_setup_webrtc_routes_registers_routes_when_webrtc_is_available(self):
        """WebRTC routes should be registered when dependencies are available."""
        app = FastAPI()
        args = argparse.Namespace(
            downloads_folder=None, esp32=False, host="localhost", ice_servers=[]
        )

        with (
            patch("pipecat.runner.run._transport_routes_enabled", return_value=True),
            patch.dict(sys.modules, _fake_smallwebrtc_modules()),
        ):
            _setup_webrtc_routes(app, args, {})

        paths = {route.path for route in app.routes}
        self.assertIn("/api/offer", paths)
        self.assertIn("/files/{filename:path}", paths)

    def test_download_file_404s_when_downloads_folder_unconfigured(self):
        """GET /files/<name> 404s cleanly, rather than 500ing on a stale attribute name."""
        app = FastAPI()
        args = argparse.Namespace(
            downloads_folder=None, esp32=False, host="localhost", ice_servers=[]
        )

        with (
            patch("pipecat.runner.run._transport_routes_enabled", return_value=True),
            patch.dict(sys.modules, _fake_smallwebrtc_modules()),
        ):
            _setup_webrtc_routes(app, args, {})

        client = TestClient(app)
        response = client.get("/files/report.txt")

        self.assertEqual(response.status_code, 404)

    def test_download_file_serves_file_from_downloads_folder(self):
        """GET /files/<name> serves the file when a downloads folder is configured."""
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "report.txt").write_text("hello")

            app = FastAPI()
            args = argparse.Namespace(
                downloads_folder=tmpdir, esp32=False, host="localhost", ice_servers=[]
            )

            with (
                patch("pipecat.runner.run._transport_routes_enabled", return_value=True),
                patch.dict(sys.modules, _fake_smallwebrtc_modules()),
            ):
                _setup_webrtc_routes(app, args, {})

            client = TestClient(app)
            response = client.get("/files/report.txt")

            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.text, "hello")

    def test_setup_webrtc_routes_gives_handler_no_ice_servers_when_unconfigured(self):
        """The bot peer keeps its previous behaviour when nothing is configured."""
        app = FastAPI()
        args = argparse.Namespace(
            downloads_folder=None, esp32=False, host="localhost", ice_servers=[]
        )
        handler_kwargs = []

        with (
            patch("pipecat.runner.run._transport_routes_enabled", return_value=True),
            patch.dict(sys.modules, _fake_smallwebrtc_modules(handler_kwargs)),
        ):
            _setup_webrtc_routes(app, args, {})

        self.assertIsNone(handler_kwargs[0]["ice_servers"])

    def test_setup_webrtc_routes_passes_configured_ice_servers_to_handler(self):
        """Configured STUN and TURN servers must reach the bot's peer connection."""
        app = FastAPI()
        args = argparse.Namespace(
            downloads_folder=None,
            esp32=False,
            host="localhost",
            ice_servers=[
                {"urls": "stun:stun.l.google.com:19302"},
                {
                    "urls": "turn:turn.example.com:3478",
                    "username": "user",
                    "credential": "secret",
                },
            ],
        )
        handler_kwargs = []

        fake_modules = _fake_smallwebrtc_modules(handler_kwargs)
        ice_server_cls = fake_modules["pipecat.transports.smallwebrtc.connection"].IceServer

        with (
            patch("pipecat.runner.run._transport_routes_enabled", return_value=True),
            patch.dict(sys.modules, fake_modules),
        ):
            _setup_webrtc_routes(app, args, {})

        self.assertEqual(
            handler_kwargs[0]["ice_servers"],
            [
                ice_server_cls(urls="stun:stun.l.google.com:19302"),
                ice_server_cls(
                    urls="turn:turn.example.com:3478", username="user", credential="secret"
                ),
            ],
        )

    def test_setup_websocket_routes_skips_when_websocket_is_missing(self):
        """Plain WebSocket routes should be optional."""
        app = FastAPI()
        args = argparse.Namespace()

        with patch("pipecat.runner.run._transport_routes_enabled", return_value=False):
            _setup_websocket_routes(app, args, set())

        paths = {route.path for route in app.routes}
        self.assertNotIn("/ws-client", paths)

    def test_setup_websocket_routes_registers_when_websocket_is_available(self):
        """Plain WebSocket route should be registered when dependencies are available."""
        app = FastAPI()
        args = argparse.Namespace()

        with patch("pipecat.runner.run._transport_routes_enabled", return_value=True):
            _setup_websocket_routes(app, args, set())

        paths = {route.path for route in app.routes}
        self.assertIn("/ws-client", paths)

    def test_setup_telephony_routes_skips_when_websocket_is_missing(self):
        """Telephony WebSocket routes should be optional."""
        app = FastAPI()
        args = argparse.Namespace(transport=None)

        with patch("pipecat.runner.run._transport_routes_enabled", return_value=False):
            _setup_telephony_routes(app, args, set())

        paths = {route.path for route in app.routes}
        self.assertNotIn("/ws", paths)

    def test_setup_telephony_routes_registers_when_websocket_is_available(self):
        """Telephony WebSocket route should be registered when dependencies are available."""
        app = FastAPI()
        args = argparse.Namespace(transport=None)

        with patch("pipecat.runner.run._transport_routes_enabled", return_value=True):
            _setup_telephony_routes(app, args, set())

        paths = {route.path for route in app.routes}
        self.assertIn("/ws", paths)

    def test_setup_telephony_routes_registers_provider_webhook_for_selected_transport(self):
        """Provider webhook route should be registered for selected telephony transports."""
        app = FastAPI()
        args = argparse.Namespace(transport="twilio", proxy="example.ngrok.io")

        with patch("pipecat.runner.run._transport_routes_enabled", return_value=True):
            _setup_telephony_routes(app, args, set())

        post_root_routes = [
            route for route in app.routes if route.path == "/" and "POST" in route.methods
        ]
        self.assertEqual(len(post_root_routes), 1)

    def test_setup_daily_routes_skips_when_daily_is_missing(self):
        """Daily routes should be optional."""
        app = FastAPI()
        args = argparse.Namespace(dialin=False)

        with patch("pipecat.runner.run._transport_routes_enabled", return_value=False):
            _setup_daily_routes(app, args)

        paths = {route.path for route in app.routes}
        self.assertNotIn("/daily", paths)

    def test_setup_daily_routes_registers_when_daily_is_available(self):
        """Daily route should be registered when dependencies are available."""
        app = FastAPI()
        args = argparse.Namespace(dialin=False)

        with patch("pipecat.runner.run._transport_routes_enabled", return_value=True):
            _setup_daily_routes(app, args)

        paths = {route.path for route in app.routes}
        self.assertIn("/daily", paths)

    def test_setup_daily_routes_registers_dialin_route_when_enabled(self):
        """Daily dial-in route should be registered when requested and available."""
        app = FastAPI()
        args = argparse.Namespace(dialin=True)

        with patch("pipecat.runner.run._transport_routes_enabled", return_value=True):
            _setup_daily_routes(app, args)

        paths = {route.path for route in app.routes}
        self.assertIn("/daily", paths)
        self.assertIn("/daily-dialin-webhook", paths)

    # --- SIP: the trunk webhook and /start with transport "sip" -------------------------

    SIP_CLIENT = {
        "username": "trunk-0a1b2c3d-9f8e7d6c5b4a3f2e",
        "password": "per-call-secret",
        "domain": "acme.sip-us.daily.co",
        "transport": "udp",
    }

    def _notification(self, **overrides):
        return {
            "event": "sip_trunk.incoming",
            "trunk": {"id": "trunk-1", "trunk_name": "support"},
            "sip_client": self.SIP_CLIENT,
            "call": {"sipCallIdHeader": "call-abc", "From": "+15550001", "To": "sip:x"},
            "domain": "acme",
            **overrides,
        }

    def _sip_webhook_app(self):
        app = FastAPI()
        with patch("pipecat.runner.run._transport_routes_enabled", return_value=True):
            _setup_sip_routes(app, argparse.Namespace(transport="sip"))
        bot_module = MagicMock()
        start = patch("pipecat.runner.run._start_bot_session")
        get_bot = patch("pipecat.runner.run._get_bot_module", return_value=bot_module)
        return app, bot_module, start, get_bot

    def test_setup_sip_routes_skips_when_sip_is_missing(self):
        app = FastAPI()
        with patch("pipecat.runner.run._transport_routes_enabled", return_value=False):
            _setup_sip_routes(app, argparse.Namespace(transport="sip"))
        self.assertNotIn("/daily-sip-trunk-webhook", {route.path for route in app.routes})

    def test_setup_sip_routes_registers_the_trunk_webhook(self):
        app = FastAPI()
        with patch("pipecat.runner.run._transport_routes_enabled", return_value=True):
            _setup_sip_routes(app, argparse.Namespace(transport="sip"))
        self.assertIn("/daily-sip-trunk-webhook", {route.path for route in app.routes})

    def test_sip_trunk_webhook_rejects_non_json(self):
        app, bot_module, start, get_bot = self._sip_webhook_app()
        with start as start_mock, get_bot:
            response = TestClient(app).post(
                "/daily-sip-trunk-webhook",
                content="not json",
                headers={"Content-Type": "application/json"},
            )
        self.assertEqual(response.status_code, 400)
        start_mock.assert_not_called()

    def test_sip_trunk_webhook_acknowledges_the_test_probe_without_starting(self):
        app, bot_module, start, get_bot = self._sip_webhook_app()
        with start as start_mock, get_bot, patch.dict("os.environ", {}, clear=True):
            response = TestClient(app).post(
                "/daily-sip-trunk-webhook", json={"event": "sip_trunk.test", "timestamp": 1}
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "OK"})
        start_mock.assert_not_called()
        bot_module.bot.assert_not_called()

    def test_sip_trunk_webhook_never_falls_back_to_the_environment_account(self):
        app, bot_module, start, get_bot = self._sip_webhook_app()
        env = {"SIP_USER": "1001", "SIP_PASS": "secret", "SIP_DOMAIN": "sip.example.com"}
        for body in (
            self._notification(sip_client=None),
            self._notification(sip_client={"username": "u", "domain": "d"}),
            self._notification(call={}),
        ):
            with self.subTest(body=body), start as start_mock, get_bot:
                with patch.dict("os.environ", env, clear=True):
                    response = TestClient(app).post("/daily-sip-trunk-webhook", json=body)
                self.assertEqual(response.status_code, 400)
                self.assertIn("sip_client", response.json()["detail"])
                start_mock.assert_not_called()

    def test_sip_trunk_webhook_starts_the_bot_on_the_notified_account(self):
        from pipecat.runner.types import SIPRunnerArguments

        app, bot_module, start, get_bot = self._sip_webhook_app()
        notification = self._notification()
        with start as start_mock, get_bot, patch.dict("os.environ", {}, clear=True):
            response = TestClient(app).post("/daily-sip-trunk-webhook", json=notification)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "OK", "sessionId": "call-abc"})
        start_mock.assert_called_once()
        runner_args = bot_module.bot.call_args.args[0]
        self.assertIsInstance(runner_args, SIPRunnerArguments)
        self.assertEqual(runner_args.user, self.SIP_CLIENT["username"])
        self.assertEqual(runner_args.password, "per-call-secret")
        self.assertEqual(runner_args.domain, "acme.sip-us.daily.co")
        self.assertEqual(runner_args.transport, "udp")
        self.assertEqual(runner_args.body, notification)
        self.assertEqual(runner_args.session_id, "call-abc")
        self.assertFalse(runner_args.handle_sigint)

    def test_sip_server_sessions_wait_for_transferred_calls_leaving_signals_to_uvicorn(self):
        notification = self._notification()
        for path, body in (
            ("/daily-sip-trunk-webhook", notification),
            ("/start", {"transport": "sip", "body": {"sip_client": self.SIP_CLIENT}}),
        ):
            with self.subTest(path=path):
                app, bot_module, start, get_bot = self._sip_webhook_app()
                _setup_unified_start_route(
                    app, argparse.Namespace(transport=None, ice_servers=[]), {}
                )
                bot_module.bot = AsyncMock()
                wait = patch("pipecat.runner.run._wait_for_sip_call_transfers", AsyncMock())
                with (
                    start as start_mock,
                    get_bot,
                    wait as wait_mock,
                    patch("pipecat.runner.run._transport_routes_enabled", return_value=True),
                    patch.dict("os.environ", {}, clear=True),
                ):
                    response = TestClient(app).post(path, json=body)
                    self.assertEqual(response.status_code, 200)
                    asyncio.run(start_mock.call_args.args[0])

                bot_module.bot.assert_awaited_once()
                wait_mock.assert_awaited_once_with(handle_signals=False)

    def _start_app(self, transport=None):
        app = FastAPI()
        _setup_unified_start_route(app, argparse.Namespace(transport=transport, ice_servers=[]), {})
        return app

    def test_start_sip_starts_the_bot_from_the_body_account(self):
        from pipecat.runner.types import SIPRunnerArguments

        bot_module = MagicMock()
        with (
            patch("pipecat.runner.run._transport_routes_enabled", return_value=True),
            patch("pipecat.runner.run._get_bot_module", return_value=bot_module),
            patch("pipecat.runner.run._start_bot_session") as start_mock,
            patch.dict("os.environ", {}, clear=True),
        ):
            response = TestClient(self._start_app()).post(
                "/start", json={"transport": "sip", "body": {"sip_client": self.SIP_CLIENT}}
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn("sessionId", response.json())
        start_mock.assert_called_once()
        runner_args = bot_module.bot.call_args.args[0]
        self.assertIsInstance(runner_args, SIPRunnerArguments)
        self.assertEqual(runner_args.user, self.SIP_CLIENT["username"])
        self.assertEqual(runner_args.body, {"sip_client": self.SIP_CLIENT})
        self.assertEqual(runner_args.session_id, response.json()["sessionId"])

    def test_start_sip_without_any_account_is_a_400(self):
        with (
            patch("pipecat.runner.run._transport_routes_enabled", return_value=True),
            patch("pipecat.runner.run._get_bot_module") as get_bot,
            patch("pipecat.runner.run._start_bot_session") as start_mock,
            patch("pipecat.runner.sip.DailyRESTHelper") as helper_cls,
            patch.dict("os.environ", {}, clear=True),
        ):
            response = TestClient(self._start_app()).post("/start", json={"transport": "sip"})

        self.assertEqual(response.status_code, 400)
        self.assertIn("SIP account", response.json()["detail"])
        helper_cls.assert_not_called()
        get_bot.assert_not_called()
        start_mock.assert_not_called()

    def test_start_sip_is_rejected_by_a_daily_only_server(self):
        with patch("pipecat.runner.run._transport_routes_enabled", return_value=True):
            response = TestClient(self._start_app(transport="daily")).post(
                "/start", json={"transport": "sip", "body": {"sip_client": self.SIP_CLIENT}}
            )
        self.assertEqual(response.status_code, 400)
        self.assertIn("not allowed", response.json()["detail"])

    def test_startup_message_sip_lists_start_and_the_trunk_webhook(self):
        args = argparse.Namespace(transport="sip", host="localhost", port=7860)

        with patch("pipecat.runner.run._transport_routes_enabled", return_value=True):
            output = self._capture_startup_message(args)
        self.assertIn("Bot ready! (SIP)", output)
        self.assertIn("POST http://localhost:7860/start", output)
        self.assertIn("http://localhost:7860/daily-sip-trunk-webhook", output)

        with patch("pipecat.runner.run._transport_routes_enabled", return_value=False):
            output = self._capture_startup_message(args)
        self.assertIn("SIP disabled", output)

    def test_websocket_routes_require_fastapi_and_websockets(self):
        with patch(
            "pipecat.runner.run._is_module_available",
            side_effect=lambda module: module == "fastapi",
        ) as is_module_available:
            self.assertFalse(_transport_routes_enabled("websocket"))

        self.assertEqual(
            [call.args[0] for call in is_module_available.call_args_list],
            ["fastapi", "websockets"],
        )

    def test_start_rejects_disabled_transport_before_running_bot(self):
        app = FastAPI()
        args = argparse.Namespace(transport=None, ice_servers=[])
        _setup_unified_start_route(app, args, {})

        with patch("pipecat.runner.run._transport_routes_enabled", return_value=False):
            response = TestClient(app).post("/start", json={"transport": "daily"})

        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.json()["detail"],
            (
                "Transport 'daily' is disabled in this runner environment. "
                "Check the startup banner for enabled transports."
            ),
        )

    def test_startup_message_all_transports_shows_open_url_and_transport_status(self):
        args = argparse.Namespace(
            transport=None, host="localhost", port=7860, ws_auth="none", allowed_origins=[]
        )

        def routes_enabled(transport: str) -> bool:
            return transport in {"telephony", "websocket"}

        with patch("pipecat.runner.run._transport_routes_enabled", side_effect=routes_enabled):
            output = self._capture_startup_message(args)

        self.assertEqual(
            output,
            (
                "\n"
                "🚀 Bot ready!\n"
                "   → Open: http://localhost:7860\n"
                "   → Enabled transports: telephony, websocket\n"
                "   → Disabled transports: daily (install pipecat-ai[daily]), "
                "livekit (install pipecat-ai[livekit]), "
                "webrtc (install pipecat-ai[webrtc]), "
                "moq (install pipecat-ai[moq]), "
                "sip (install pipecat-ai[sip])\n"
                "   → Allowed origins: all (no restriction)\n"
                "\n"
            ),
        )

    def test_startup_message_all_transports_omits_disabled_status_when_all_enabled(self):
        args = argparse.Namespace(
            transport=None, host="localhost", port=7860, ws_auth="none", allowed_origins=[]
        )

        with patch("pipecat.runner.run._transport_routes_enabled", return_value=True):
            output = self._capture_startup_message(args)

        self.assertEqual(
            output,
            (
                "\n"
                "🚀 Bot ready!\n"
                "   → Open: http://localhost:7860\n"
                "   → Enabled transports: daily, livekit, webrtc, telephony, websocket, moq, sip\n"
                "   → Allowed origins: all (no restriction)\n"
                "\n"
            ),
        )

    def test_startup_message_webrtc_uses_root_open_url(self):
        args = argparse.Namespace(
            transport="webrtc", host="localhost", port=7860, esp32=False, whatsapp=False
        )

        with patch("pipecat.runner.run._transport_routes_enabled", return_value=True):
            output = self._capture_startup_message(args)

        self.assertIn("   → Open: http://localhost:7860\n", output)
        self.assertNotIn("/client", output)

    def test_startup_message_daily_uses_root_open_url(self):
        args = argparse.Namespace(transport="daily", host="localhost", port=7860, dialin=False)

        with patch("pipecat.runner.run._transport_routes_enabled", return_value=True):
            output = self._capture_startup_message(args)

        self.assertIn("   → Open: http://localhost:7860\n", output)
        self.assertNotIn("/daily in your browser", output)

    def test_startup_message_loopback_host_prints_no_mobile_link(self):
        args = argparse.Namespace(
            transport="webrtc", host="127.0.0.1", port=7860, esp32=False, whatsapp=False
        )

        with patch("pipecat.runner.run._transport_routes_enabled", return_value=True):
            output = self._capture_startup_message(args)

        self.assertNotIn("Mobile", output)

    def test_startup_message_network_host_prints_mobile_link_and_qr(self):
        args = argparse.Namespace(
            transport="webrtc", host="192.168.1.20", port=7860, esp32=False, whatsapp=False
        )

        with patch("pipecat.runner.run._transport_routes_enabled", return_value=True):
            output = self._capture_startup_message(args)

        self.assertIn(
            "   → Mobile: pipecat://connect?url=http://192.168.1.20:7860\n",
            output,
        )
        self.assertIn("▄", output)

    def test_startup_message_all_interfaces_uses_lan_address(self):
        args = argparse.Namespace(
            transport=None, host="0.0.0.0", port=7860, ws_auth="none", allowed_origins=[]
        )

        with (
            patch("pipecat.runner.run._transport_routes_enabled", return_value=True),
            patch("pipecat.runner.run.socket.socket") as socket_factory,
        ):
            sock = socket_factory.return_value.__enter__.return_value
            sock.getsockname.return_value = ("10.0.0.5", 50000)
            output = self._capture_startup_message(args)

        self.assertIn("   → Mobile: pipecat://connect?url=http://10.0.0.5:7860\n", output)

    def test_startup_message_daily_mobile_link_names_no_transport(self):
        args = argparse.Namespace(transport="daily", host="192.168.1.20", port=7860, dialin=False)

        with patch("pipecat.runner.run._transport_routes_enabled", return_value=True):
            output = self._capture_startup_message(args)

        self.assertIn("   → Mobile: pipecat://connect?url=http://192.168.1.20:7860\n", output)

    def test_startup_message_telephony_keeps_provider_endpoint_details(self):
        args = argparse.Namespace(
            transport="twilio",
            host="localhost",
            port=7860,
            proxy="example.ngrok.io",
            ws_auth="none",
            allowed_origins=[],
        )

        with patch("pipecat.runner.run._transport_routes_enabled", return_value=True):
            output = self._capture_startup_message(args)

        self.assertIn("   → Open: http://localhost:7860\n", output)
        self.assertIn("   → XML webhook: http://localhost:7860/\n", output)
        self.assertIn("   → WebSocket:   ws://localhost:7860/ws\n", output)


class TestFileUploadsRoute(unittest.TestCase):
    """POST /files must always be registered so an unconfigured uploads folder
    fails with a clear 503 from the handler itself, rather than 404ing on the
    exact path and falling through to Starlette's redirect_slashes, which
    (because GET /files/{filename:path} also matches the slash-appended
    path) turns into a confusing 307 followed by a 405.
    """

    def test_registers_the_route_even_without_storage_configured(self):
        app = FastAPI()
        with patch("pipecat.runner.run.RUNNER_FILE_STORAGE", None):
            _setup_file_uploads_routes(app, {})

        paths = {route.path for route in app.routes}
        self.assertIn("/files", paths)

    def test_returns_503_directly_when_storage_not_configured(self):
        app = FastAPI()
        with patch("pipecat.runner.run.RUNNER_FILE_STORAGE", None):
            _setup_file_uploads_routes(app, {})
            client = TestClient(app, follow_redirects=False)

            response = client.post("/files", files={"file": ("a.txt", b"hi")})

        self.assertEqual(response.status_code, 503)

    def test_saves_file_when_storage_is_configured(self):
        app = FastAPI()
        fake_storage = MagicMock()
        fake_storage.save = AsyncMock(return_value="pipecat:abc123")

        with patch("pipecat.runner.run.RUNNER_FILE_STORAGE", fake_storage):
            _setup_file_uploads_routes(app, {})
            client = TestClient(app)

            response = client.post("/files", files={"file": ("a.txt", b"hello")})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["source"], {"type": "url", "url": "pipecat:abc123"})

    def test_storage_save_failure_returns_clean_500(self):
        """A backend-specific save error (not just OSError) becomes a clean 500."""
        app = FastAPI()
        fake_storage = MagicMock()
        fake_storage.save = AsyncMock(side_effect=RuntimeError("AccessDenied: no PutObject"))

        with patch("pipecat.runner.run.RUNNER_FILE_STORAGE", fake_storage):
            _setup_file_uploads_routes(app, {})
            client = TestClient(app)

            response = client.post("/files", files={"file": ("a.txt", b"hello")})

        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["detail"], "Failed to save file")


class TestResolveFileStorage(unittest.TestCase):
    """The uploads backend comes from the bot module's ``create_file_storage()``
    when it defines one, falling back to ``-u/--uploads-folder`` local storage."""

    @staticmethod
    def _args(uploads_folder=None):
        return argparse.Namespace(uploads_folder=uploads_folder, uploads_folder_max_files=10)

    def test_bot_module_factory_wins_over_the_uploads_folder_flag(self):
        fake_storage = MagicMock()
        bot_module = types.SimpleNamespace(create_file_storage=lambda: fake_storage)

        with patch("pipecat.runner.run._get_bot_module", return_value=bot_module):
            resolved = _resolve_file_storage(self._args(uploads_folder="/tmp/uploads"))

        self.assertIs(resolved, fake_storage)

    def test_factory_returning_none_disables_uploads_despite_the_flag(self):
        bot_module = types.SimpleNamespace(create_file_storage=lambda: None)

        with patch("pipecat.runner.run._get_bot_module", return_value=bot_module):
            resolved = _resolve_file_storage(self._args(uploads_folder="/tmp/uploads"))

        self.assertIsNone(resolved)

    def test_uploads_folder_flag_backs_uploads_with_local_storage(self):
        from pipecat.utils.file_storage import LocalFileStorage

        bot_module = types.SimpleNamespace()
        with (
            patch("pipecat.runner.run._get_bot_module", return_value=bot_module),
            tempfile.TemporaryDirectory() as uploads_folder,
        ):
            resolved = _resolve_file_storage(self._args(uploads_folder=uploads_folder))

        self.assertIsInstance(resolved, LocalFileStorage)

    def test_no_factory_and_no_flag_disables_uploads(self):
        with patch("pipecat.runner.run._get_bot_module", side_effect=ImportError("no bot")):
            self.assertIsNone(_resolve_file_storage(self._args()))

    def test_async_factory_is_rejected_loudly(self):
        async def create_file_storage():
            return MagicMock()

        bot_module = types.SimpleNamespace(create_file_storage=create_file_storage)
        with patch("pipecat.runner.run._get_bot_module", return_value=bot_module):
            with self.assertRaises(TypeError):
                _resolve_file_storage(self._args())


class TestSessionScopedUploads(unittest.TestCase):
    """POST /sessions/{session_id}/files mirrors Pipecat Cloud's session-scoped
    routes; a session's uploads are tracked and deleted when the session ends.
    """

    def _app(self, active_sessions):
        app = FastAPI()
        _setup_file_uploads_routes(app, active_sessions)
        return app

    def test_unknown_session_404s(self):
        fake_storage = MagicMock()
        with patch("pipecat.runner.run.RUNNER_FILE_STORAGE", fake_storage):
            client = TestClient(self._app({}))
            response = client.post("/sessions/nope/files", files={"file": ("a.txt", b"hi")})

        self.assertEqual(response.status_code, 404)
        fake_storage.save.assert_not_called()

    def test_active_session_upload_is_saved_and_tracked(self):
        fake_storage = MagicMock()
        fake_storage.save = AsyncMock(return_value="pipecat:abc123")

        with (
            patch("pipecat.runner.run.RUNNER_FILE_STORAGE", fake_storage),
            patch.dict("pipecat.runner.run._SESSION_UPLOAD_URLS", {}, clear=True),
        ):
            client = TestClient(self._app({"sess-1": {}}))
            response = client.post("/sessions/sess-1/files", files={"file": ("a.txt", b"hi")})

            from pipecat.runner.run import _SESSION_UPLOAD_URLS

            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["source"], {"type": "url", "url": "pipecat:abc123"})
            self.assertEqual(_SESSION_UPLOAD_URLS, {"sess-1": ["pipecat:abc123"]})

    def test_sessionless_upload_is_not_tracked(self):
        fake_storage = MagicMock()
        fake_storage.save = AsyncMock(return_value="pipecat:abc123")

        with (
            patch("pipecat.runner.run.RUNNER_FILE_STORAGE", fake_storage),
            patch.dict("pipecat.runner.run._SESSION_UPLOAD_URLS", {}, clear=True),
        ):
            client = TestClient(self._app({}))
            response = client.post("/files", files={"file": ("a.txt", b"hi")})

            from pipecat.runner.run import _SESSION_UPLOAD_URLS

            self.assertEqual(response.status_code, 200)
            self.assertEqual(_SESSION_UPLOAD_URLS, {})

    def test_session_files_route_wins_over_webrtc_session_proxy(self):
        """Registration order in _configure_server_app: the upload route must be
        added before the catch-all /sessions/{session_id}/{path:path} proxy, or
        uploads would get swallowed by the proxy's 200 stub."""
        app = FastAPI()
        active_sessions = {"sess-1": {}}
        _setup_file_uploads_routes(app, active_sessions)
        args = argparse.Namespace(
            downloads_folder=None, esp32=False, host="localhost", ice_servers=[]
        )
        with (
            patch("pipecat.runner.run._transport_routes_enabled", return_value=True),
            patch.dict(sys.modules, _fake_smallwebrtc_modules()),
        ):
            _setup_webrtc_routes(app, args, active_sessions)

        with patch("pipecat.runner.run.RUNNER_FILE_STORAGE", None):
            client = TestClient(app)
            response = client.post("/sessions/sess-1/files", files={"file": ("a.txt", b"hi")})

        # The upload handler answers (503: storage unconfigured), not the proxy (200).
        self.assertEqual(response.status_code, 503)


class TestRunBotSessionCleanup(unittest.IsolatedAsyncioTestCase):
    async def test_session_end_deletes_uploads_and_releases_session(self):
        from pipecat.runner.run import _run_bot_session

        fake_storage = MagicMock()
        fake_storage.delete = AsyncMock()
        active_sessions = {"sess-1": {}}

        async def bot():
            pass

        with (
            patch("pipecat.runner.run.RUNNER_FILE_STORAGE", fake_storage),
            patch.dict(
                "pipecat.runner.run._SESSION_UPLOAD_URLS",
                {"sess-1": ["pipecat:aaa", "pipecat:bbb"]},
                clear=True,
            ),
        ):
            await _run_bot_session(bot(), "sess-1", active_sessions)

            from pipecat.runner.run import _SESSION_UPLOAD_URLS

            self.assertEqual(active_sessions, {})
            self.assertEqual(_SESSION_UPLOAD_URLS, {})
        fake_storage.delete.assert_any_await("pipecat:aaa")
        fake_storage.delete.assert_any_await("pipecat:bbb")

    async def test_cleanup_runs_even_when_the_bot_raises(self):
        from pipecat.runner.run import _run_bot_session

        fake_storage = MagicMock()
        fake_storage.delete = AsyncMock()
        active_sessions = {"sess-1": {}}

        async def bot():
            raise RuntimeError("boom")

        with (
            patch("pipecat.runner.run.RUNNER_FILE_STORAGE", fake_storage),
            patch.dict(
                "pipecat.runner.run._SESSION_UPLOAD_URLS", {"sess-1": ["pipecat:aaa"]}, clear=True
            ),
        ):
            with self.assertRaises(RuntimeError):
                await _run_bot_session(bot(), "sess-1", active_sessions)

        self.assertEqual(active_sessions, {})
        fake_storage.delete.assert_awaited_once_with("pipecat:aaa")

    async def test_delete_failure_is_swallowed(self):
        """A backend delete error must not propagate out of session teardown."""
        from pipecat.runner.run import _run_bot_session

        fake_storage = MagicMock()
        fake_storage.delete = AsyncMock(side_effect=RuntimeError("AccessDenied"))

        async def bot():
            pass

        with (
            patch("pipecat.runner.run.RUNNER_FILE_STORAGE", fake_storage),
            patch.dict(
                "pipecat.runner.run._SESSION_UPLOAD_URLS", {"sess-1": ["pipecat:aaa"]}, clear=True
            ),
        ):
            await _run_bot_session(bot(), "sess-1", {"sess-1": {}})


@unittest.skipUnless(LIVEKIT_AVAILABLE, "livekit package not installed")
class TestLiveKitRunnerRoutes(unittest.TestCase):
    def test_livekit_credentials_raises_when_unconfigured(self):
        from pipecat.runner.livekit import livekit_credentials

        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(Exception, "LIVEKIT_URL"):
                livekit_credentials()

    def test_livekit_credentials_returns_configured_values(self):
        from pipecat.runner.livekit import livekit_credentials

        env = {
            "LIVEKIT_URL": "wss://test.livekit.cloud",
            "LIVEKIT_API_KEY": "key",
            "LIVEKIT_API_SECRET": "secret",
        }
        with patch.dict("os.environ", env, clear=True):
            url, api_key, api_secret = livekit_credentials()
        self.assertEqual((url, api_key, api_secret), (env["LIVEKIT_URL"], "key", "secret"))

    def test_generate_session_tokens_suffixes_identity_with_session_id(self):
        """Regression: fixed identities collide across concurrent sessions sharing
        a room (e.g. a fixed LIVEKIT_ROOM_NAME), evicting the earlier participant.
        """
        import uuid

        import jwt

        from pipecat.runner.livekit import generate_session_tokens

        agent_token_1, user_token_1 = generate_session_tokens(
            "shared-room", str(uuid.uuid4()), "key", "secret"
        )
        agent_token_2, user_token_2 = generate_session_tokens(
            "shared-room", str(uuid.uuid4()), "key", "secret"
        )

        def identity(token: str) -> str:
            return jwt.decode(token, options={"verify_signature": False})["sub"]

        identities = {
            identity(agent_token_1),
            identity(user_token_1),
            identity(agent_token_2),
            identity(user_token_2),
        }
        self.assertEqual(
            len(identities), 4, "every session/role pair should have a unique identity"
        )


class TestWsAuthTokens(unittest.TestCase):
    """Unit tests for the HMAC WebSocket session token helpers."""

    # --- _generate_ws_token ---

    def test_generate_token_has_two_parts(self):
        token = _generate_ws_token()
        parts = token.split(".")
        self.assertEqual(len(parts), 2, "Token must be <payload>.<signature>")

    def test_generate_token_is_unique(self):
        self.assertNotEqual(_generate_ws_token(), _generate_ws_token())

    # --- _verify_and_consume_ws_token ---

    def test_validate_accepts_fresh_token(self):
        token = _generate_ws_token()
        self.assertTrue(_verify_and_consume_ws_token(set(), token))

    def test_validate_consumes_token_on_success(self):
        used: set[str] = set()
        token = _generate_ws_token()
        _verify_and_consume_ws_token(used, token)
        self.assertIn(token, used)

    def test_validate_rejects_replayed_token(self):
        used: set[str] = set()
        token = _generate_ws_token()
        self.assertTrue(_verify_and_consume_ws_token(used, token))
        self.assertFalse(_verify_and_consume_ws_token(used, token))

    def test_validate_rejects_expired_token(self):
        with patch("pipecat.runner.run.time") as mock_time:
            mock_time.time.return_value = 1_000_000_000
            token = _generate_ws_token(ttl=300)
            mock_time.time.return_value = 1_000_000_000 + 301
            self.assertFalse(_verify_and_consume_ws_token(set(), token))

    def test_validate_rejects_tampered_signature(self):
        token = _generate_ws_token()
        payload, _ = token.rsplit(".", 1)
        self.assertFalse(_verify_and_consume_ws_token(set(), f"{payload}.badsignature"))

    def test_validate_rejects_tampered_payload(self):
        import base64
        import json

        _, sig = _generate_ws_token().rsplit(".", 1)
        bad_payload = (
            base64.urlsafe_b64encode(json.dumps({"exp": 9_999_999_999}).encode())
            .decode()
            .rstrip("=")
        )
        self.assertFalse(_verify_and_consume_ws_token(set(), f"{bad_payload}.{sig}"))

    def test_validate_rejects_malformed_token_no_dot(self):
        self.assertFalse(_verify_and_consume_ws_token(set(), "nodothere"))

    def test_validate_rejects_malformed_token_bad_base64(self):
        self.assertFalse(_verify_and_consume_ws_token(set(), "!!!.invalidsig"))

    # --- _extract_ws_token ---

    def test_extract_reads_authorization_bearer_header(self):
        ws = MagicMock()
        ws.headers.get.return_value = "Bearer mytoken"
        ws.query_params.get.return_value = None
        self.assertEqual(_extract_ws_token(ws), "mytoken")

    def test_extract_bearer_is_case_insensitive(self):
        ws = MagicMock()
        ws.headers.get.return_value = "BEARER mytoken"
        ws.query_params.get.return_value = None
        self.assertEqual(_extract_ws_token(ws), "mytoken")

    def test_extract_falls_back_to_query_param(self):
        ws = MagicMock()
        ws.headers.get.return_value = ""
        ws.query_params.get.return_value = "qptoken"
        self.assertEqual(_extract_ws_token(ws), "qptoken")

    def test_extract_prefers_header_over_query_param(self):
        ws = MagicMock()
        ws.headers.get.return_value = "Bearer headertoken"
        ws.query_params.get.return_value = "qptoken"
        self.assertEqual(_extract_ws_token(ws), "headertoken")

    def test_extract_returns_none_when_absent(self):
        ws = MagicMock()
        ws.headers.get.return_value = ""
        ws.query_params.get.return_value = None
        self.assertIsNone(_extract_ws_token(ws))


class TestWsAuthRouteRegistration(unittest.TestCase):
    """Route registration tests for path-token WebSocket variants."""

    def test_websocket_routes_register_path_token_route(self):
        app = FastAPI()
        args = argparse.Namespace(ws_auth="token")

        with patch("pipecat.runner.run._transport_routes_enabled", return_value=True):
            _setup_websocket_routes(app, args, set())

        paths = {route.path for route in app.routes}
        self.assertIn("/ws-client", paths)
        self.assertIn("/ws-client/{token}", paths)

    def test_telephony_routes_register_path_token_route(self):
        app = FastAPI()
        args = argparse.Namespace(transport=None, ws_auth="token")

        with patch("pipecat.runner.run._transport_routes_enabled", return_value=True):
            _setup_telephony_routes(app, args, set())

        paths = {route.path for route in app.routes}
        self.assertIn("/ws", paths)
        self.assertIn("/ws/{token}", paths)


class TestWsAuthStartEndpoint(unittest.TestCase):
    """Tests for /start returning HMAC tokens when ws_auth='token'."""

    def _make_app(self, ws_auth: str) -> FastAPI:
        app = FastAPI()
        args = argparse.Namespace(
            transport=None,
            ws_auth=ws_auth,
            host="localhost",
            port=7860,
            ice_servers=[],
        )
        _setup_unified_start_route(app, args, {})
        return app

    def test_start_websocket_returns_none_when_auth_disabled(self):
        app = self._make_app(ws_auth="none")
        with patch("pipecat.runner.run._transport_routes_enabled", return_value=True):
            response = TestClient(app).post("/start", json={"transport": "websocket"})
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.json().get("token"))

    def test_start_websocket_returns_real_token_when_auth_enabled(self):
        app = self._make_app(ws_auth="token")
        with patch("pipecat.runner.run._transport_routes_enabled", return_value=True):
            response = TestClient(app).post("/start", json={"transport": "websocket"})
        self.assertEqual(response.status_code, 200)
        token = response.json()["token"]
        self.assertNotEqual(token, None)
        # Token must be a valid, fresh HMAC token
        self.assertTrue(_verify_and_consume_ws_token(set(), token))

    def test_start_telephony_omits_token_when_auth_disabled(self):
        app = self._make_app(ws_auth="none")
        with patch("pipecat.runner.run._transport_routes_enabled", return_value=True):
            response = TestClient(app).post("/start", json={"transport": "twilio"})
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("token", response.json())

    def test_start_telephony_returns_token_when_auth_enabled(self):
        app = self._make_app(ws_auth="token")
        with patch("pipecat.runner.run._transport_routes_enabled", return_value=True):
            response = TestClient(app).post("/start", json={"transport": "twilio"})
        self.assertEqual(response.status_code, 200)
        token = response.json().get("token")
        self.assertIsNotNone(token)
        self.assertTrue(_verify_and_consume_ws_token(set(), token))


class TestWsAuthConnectionBehavior(unittest.TestCase):
    """WebSocket connection tests verifying auth enforcement at the ASGI layer."""

    def _make_ws_client_app(self, ws_auth: str) -> tuple[FastAPI, set]:
        app = FastAPI()
        args = argparse.Namespace(ws_auth=ws_auth, allowed_origins=[])
        used: set[str] = set()
        with patch("pipecat.runner.run._transport_routes_enabled", return_value=True):
            _setup_websocket_routes(app, args, used)
        return app, used

    def _make_telephony_app(self, ws_auth: str) -> tuple[FastAPI, set]:
        app = FastAPI()
        args = argparse.Namespace(ws_auth=ws_auth, transport=None, allowed_origins=[])
        used: set[str] = set()
        with patch("pipecat.runner.run._transport_routes_enabled", return_value=True):
            _setup_telephony_routes(app, args, used)
        return app, used

    # /ws-client (plain WebSocket)

    def test_plain_ws_rejects_without_token_when_auth_enabled(self):
        app, _ = self._make_ws_client_app(ws_auth="token")
        with self.assertRaises(WebSocketDisconnect) as cm:
            with TestClient(app).websocket_connect("/ws-client"):
                pass
        self.assertEqual(cm.exception.code, 4003)

    def test_plain_ws_rejects_invalid_token_in_query_param(self):
        app, _ = self._make_ws_client_app(ws_auth="token")
        with self.assertRaises(WebSocketDisconnect) as cm:
            with TestClient(app).websocket_connect("/ws-client?token=badtoken"):
                pass
        self.assertEqual(cm.exception.code, 4003)

    def test_plain_ws_accepts_valid_token_in_query_param(self):
        app, _ = self._make_ws_client_app(ws_auth="token")
        token = _generate_ws_token()
        with patch("pipecat.runner.run._run_websocket_bot", new=AsyncMock()):
            with TestClient(app).websocket_connect(f"/ws-client?token={token}"):
                pass  # connection accepted; bot mock returns immediately

    def test_plain_ws_accepts_valid_token_in_path(self):
        app, _ = self._make_ws_client_app(ws_auth="token")
        token = _generate_ws_token()
        with patch("pipecat.runner.run._run_websocket_bot", new=AsyncMock()):
            with TestClient(app).websocket_connect(f"/ws-client/{token}"):
                pass

    def test_plain_ws_rejects_replayed_token(self):
        app, used = self._make_ws_client_app(ws_auth="token")
        token = _generate_ws_token()
        used.add(token)  # mark already consumed
        with self.assertRaises(WebSocketDisconnect) as cm:
            with TestClient(app).websocket_connect(f"/ws-client?token={token}"):
                pass
        self.assertEqual(cm.exception.code, 4003)

    def test_plain_ws_allows_any_connection_when_auth_disabled(self):
        app, _ = self._make_ws_client_app(ws_auth="none")
        with patch("pipecat.runner.run._run_websocket_bot", new=AsyncMock()):
            with TestClient(app).websocket_connect("/ws-client"):
                pass

    # /ws (telephony WebSocket)

    def test_telephony_ws_rejects_without_token_when_auth_enabled(self):
        app, _ = self._make_telephony_app(ws_auth="token")
        with self.assertRaises(WebSocketDisconnect) as cm:
            with TestClient(app).websocket_connect("/ws"):
                pass
        self.assertEqual(cm.exception.code, 4003)

    def test_telephony_ws_accepts_valid_token_in_path(self):
        app, _ = self._make_telephony_app(ws_auth="token")
        token = _generate_ws_token()
        with patch("pipecat.runner.run._run_telephony_bot", new=AsyncMock()):
            with TestClient(app).websocket_connect(f"/ws/{token}"):
                pass

    def test_telephony_ws_allows_any_connection_when_auth_disabled(self):
        app, _ = self._make_telephony_app(ws_auth="none")
        with patch("pipecat.runner.run._run_telephony_bot", new=AsyncMock()):
            with TestClient(app).websocket_connect("/ws"):
                pass


class TestRunnerBody(unittest.IsolatedAsyncioTestCase):
    """``--runner-body`` reaches WebSocket sessions, which have no /start body."""

    async def test_telephony_bot_gets_the_runner_body(self):
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            f.write("image_path: cat.jpg\n")
        self.addCleanup(os.unlink, f.name)
        bot_module = types.SimpleNamespace(bot=AsyncMock())
        args = argparse.Namespace(runner_body=f.name)

        with patch("pipecat.runner.run._get_bot_module", return_value=bot_module):
            await _run_telephony_bot(MagicMock(), args)

        runner_args = bot_module.bot.await_args.args[0]
        self.assertEqual(runner_args.body, {"image_path": "cat.jpg"})

    async def test_telephony_bot_without_a_runner_body(self):
        bot_module = types.SimpleNamespace(bot=AsyncMock())
        args = argparse.Namespace(runner_body=None)

        with patch("pipecat.runner.run._get_bot_module", return_value=bot_module):
            await _run_telephony_bot(MagicMock(), args)

        self.assertIsNone(bot_module.bot.await_args.args[0].body)


class TestDeprecatedEvalTransportOption(unittest.TestCase):
    """``-t eval`` runs the dev runner's server like a run without ``-t``."""

    def test_eval_transport_runs_the_server(self):
        from pipecat.runner import run

        with (
            patch.object(sys, "argv", ["bot.py", "-t", "eval"]),
            patch.object(run, "_configure_server_app") as configure,
            patch.object(run.uvicorn, "run") as uvicorn_run,
            redirect_stdout(io.StringIO()),
        ):
            run.main()

        uvicorn_run.assert_called_once()
        self.assertIsNone(configure.call_args.args[0].transport)


class TestRunnerOutputEncoding(unittest.TestCase):
    """The runner's startup output survives streams that can't encode it (Windows redirects)."""

    def test_main_prints_startup_output_to_a_cp1252_stdout(self):
        from pipecat.runner import run

        stdout = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
        stderr = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="backslashreplace")
        with (
            patch.object(sys, "argv", ["bot.py"]),
            patch.object(sys, "stdout", stdout),
            patch.object(sys, "stderr", stderr),
            patch.object(run, "_configure_server_app"),
            patch.object(run.uvicorn, "run"),
        ):
            run.main()

        stdout.flush()
        output = stdout.buffer.getvalue().decode("utf-8")
        self.assertIn("ᓚᘏᗢ PIPECAT DEVELOPMENT RUNNER", output)
        self.assertIn("🚀 Bot ready!", output)
        self.assertEqual(stderr.encoding, "utf-8")
        self.assertEqual(stderr.errors, "backslashreplace")

    def test_utf8_streams_are_left_alone(self):
        from pipecat.runner import run

        class RecordingWrapper(io.TextIOWrapper):
            reconfigured = False

            def reconfigure(self, **kwargs):
                self.reconfigured = True
                super().reconfigure(**kwargs)

        stdout = RecordingWrapper(io.BytesIO(), encoding="utf-8", errors="replace")
        stderr = RecordingWrapper(io.BytesIO(), encoding="UTF8")
        with patch.object(sys, "stdout", stdout), patch.object(sys, "stderr", stderr):
            run._ensure_utf8_output()

        self.assertFalse(stdout.reconfigured)
        self.assertFalse(stderr.reconfigured)

    def test_streams_that_are_not_text_wrappers_are_skipped(self):
        from pipecat.runner import run

        with patch.object(sys, "stdout", None), patch.object(sys, "stderr", io.StringIO()):
            run._ensure_utf8_output()


class TestAllowedOriginsUtil(unittest.TestCase):
    """Unit tests for the is_origin_allowed utility."""

    def setUp(self):
        from pipecat.utils.security.allowed_origins import is_origin_allowed

        self.is_origin_allowed = is_origin_allowed

    def test_empty_list_allows_any_origin(self):
        self.assertTrue(self.is_origin_allowed("https://example.com", []))

    def test_empty_list_allows_missing_origin(self):
        self.assertTrue(self.is_origin_allowed("", []))

    def test_matching_origin_is_allowed(self):
        self.assertTrue(self.is_origin_allowed("https://example.com", ["https://example.com"]))

    def test_non_matching_origin_is_rejected(self):
        self.assertFalse(self.is_origin_allowed("https://evil.com", ["https://example.com"]))

    def test_missing_origin_is_rejected_when_origins_configured(self):
        self.assertFalse(self.is_origin_allowed("", ["https://example.com"]))

    def test_matching_is_case_insensitive(self):
        self.assertTrue(self.is_origin_allowed("https://Example.COM", ["https://example.com"]))

    def test_multiple_allowed_origins(self):
        allowed = ["https://a.com", "https://b.com"]
        self.assertTrue(self.is_origin_allowed("https://a.com", allowed))
        self.assertTrue(self.is_origin_allowed("https://b.com", allowed))
        self.assertFalse(self.is_origin_allowed("https://c.com", allowed))


class TestWsOriginConnectionBehavior(unittest.TestCase):
    """WebSocket connection tests verifying origin enforcement at the ASGI layer."""

    def _make_ws_client_app(self, allowed_origins: list) -> FastAPI:
        app = FastAPI()
        args = argparse.Namespace(ws_auth="none", allowed_origins=allowed_origins)
        with patch("pipecat.runner.run._transport_routes_enabled", return_value=True):
            _setup_websocket_routes(app, args, set())
        return app

    def _make_telephony_app(self, allowed_origins: list) -> FastAPI:
        app = FastAPI()
        args = argparse.Namespace(ws_auth="none", transport=None, allowed_origins=allowed_origins)
        with patch("pipecat.runner.run._transport_routes_enabled", return_value=True):
            _setup_telephony_routes(app, args, set())
        return app

    # /ws-client (plain WebSocket)

    def test_plain_ws_rejects_disallowed_origin(self):
        app = self._make_ws_client_app(allowed_origins=["https://allowed.com"])
        with self.assertRaises(WebSocketDisconnect) as cm:
            with TestClient(app).websocket_connect(
                "/ws-client", headers={"Origin": "https://evil.com"}
            ):
                pass
        self.assertEqual(cm.exception.code, 4003)

    def test_plain_ws_rejects_missing_origin_when_origins_configured(self):
        app = self._make_ws_client_app(allowed_origins=["https://allowed.com"])
        with self.assertRaises(WebSocketDisconnect) as cm:
            with TestClient(app).websocket_connect("/ws-client"):
                pass
        self.assertEqual(cm.exception.code, 4003)

    def test_plain_ws_accepts_allowed_origin(self):
        app = self._make_ws_client_app(allowed_origins=["https://allowed.com"])
        with patch("pipecat.runner.run._run_websocket_bot", new=AsyncMock()):
            with TestClient(app).websocket_connect(
                "/ws-client", headers={"Origin": "https://allowed.com"}
            ):
                pass

    def test_plain_ws_allows_any_origin_when_origins_not_configured(self):
        app = self._make_ws_client_app(allowed_origins=[])
        with patch("pipecat.runner.run._run_websocket_bot", new=AsyncMock()):
            with TestClient(app).websocket_connect(
                "/ws-client", headers={"Origin": "https://anyone.com"}
            ):
                pass

    # /ws (telephony WebSocket)

    def test_telephony_ws_rejects_disallowed_origin(self):
        app = self._make_telephony_app(allowed_origins=["https://allowed.com"])
        with self.assertRaises(WebSocketDisconnect) as cm:
            with TestClient(app).websocket_connect("/ws", headers={"Origin": "https://evil.com"}):
                pass
        self.assertEqual(cm.exception.code, 4003)

    def test_telephony_ws_accepts_allowed_origin(self):
        app = self._make_telephony_app(allowed_origins=["https://allowed.com"])
        with patch("pipecat.runner.run._run_telephony_bot", new=AsyncMock()):
            with TestClient(app).websocket_connect(
                "/ws", headers={"Origin": "https://allowed.com"}
            ):
                pass


class TestIceServerParsing(unittest.TestCase):
    """Unit tests for the --ice-servers and PIPECAT_ICE_SERVERS parser."""

    def test_empty_input_yields_no_servers(self):
        self.assertEqual(_parse_ice_servers(None), [])
        self.assertEqual(_parse_ice_servers(""), [])
        self.assertEqual(_parse_ice_servers([]), [])

    def test_cli_tokens_of_bare_urls(self):
        self.assertEqual(
            _parse_ice_servers(["stun:stun.l.google.com:19302", "turn:turn.example.com:3478"]),
            [{"urls": "stun:stun.l.google.com:19302"}, {"urls": "turn:turn.example.com:3478"}],
        )

    def test_cli_token_of_json_object_keeps_credentials(self):
        self.assertEqual(
            _parse_ice_servers(
                ['{"urls": "turn:turn.example.com:3478", "username": "u", "credential": "p"}']
            ),
            [{"urls": "turn:turn.example.com:3478", "username": "u", "credential": "p"}],
        )

    def test_env_value_is_split_on_commas(self):
        self.assertEqual(
            _parse_ice_servers("stun:stun.l.google.com:19302, turn:turn.example.com:3478"),
            [{"urls": "stun:stun.l.google.com:19302"}, {"urls": "turn:turn.example.com:3478"}],
        )

    def test_env_value_may_be_a_json_array(self):
        self.assertEqual(
            _parse_ice_servers(
                '[{"urls": ["turn:turn.example.com:3478"], "username": "u", "credential": "p"},'
                ' "stun:stun.l.google.com:19302"]'
            ),
            [
                {"urls": ["turn:turn.example.com:3478"], "username": "u", "credential": "p"},
                {"urls": "stun:stun.l.google.com:19302"},
            ],
        )

    def test_null_credentials_are_dropped(self):
        self.assertEqual(
            _parse_ice_servers('{"urls": "stun:stun.example.com:3478", "username": null}'),
            [{"urls": "stun:stun.example.com:3478"}],
        )

    def test_entry_without_urls_is_rejected(self):
        with self.assertRaises(ValueError):
            _parse_ice_servers('{"username": "u", "credential": "p"}')

    def test_unsupported_key_is_rejected(self):
        with self.assertRaises(ValueError) as cm:
            _parse_ice_servers('{"urls": "turn:turn.example.com:3478", "user": "u"}')
        self.assertIn("user", str(cm.exception))

    def test_malformed_json_is_rejected(self):
        with self.assertRaises(ValueError):
            _parse_ice_servers('{"urls": ')
        with self.assertRaises(ValueError):
            _parse_ice_servers('[{"urls": "turn:turn.example.com:3478"')

    def test_json_scalar_is_rejected(self):
        with self.assertRaises(ValueError):
            _parse_ice_servers("[7]")


class TestStartIceConfig(unittest.TestCase):
    """Tests for the iceConfig the WebRTC /start response hands to clients."""

    def _post_start(self, ice_servers: list, body: dict) -> dict:
        app = FastAPI()
        args = argparse.Namespace(transport=None, ice_servers=ice_servers)
        _setup_unified_start_route(app, args, {})
        with patch("pipecat.runner.run._transport_routes_enabled", return_value=True):
            response = TestClient(app).post("/start", json={"transport": "webrtc", **body})
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_no_ice_config_without_configuration_or_request_flag(self):
        self.assertIsNone(self._post_start([], {}).get("iceConfig"))

    def test_request_flag_still_returns_the_public_stun_fallback(self):
        result = self._post_start([], {"enableDefaultIceServers": True})
        self.assertEqual(
            result["iceConfig"],
            {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        )

    def test_configured_servers_are_returned_to_the_client(self):
        configured = [
            {"urls": "turn:turn.example.com:3478", "username": "u", "credential": "p"},
        ]
        result = self._post_start(configured, {})
        self.assertEqual(result["iceConfig"], {"iceServers": configured})

    def test_configured_servers_take_precedence_over_the_fallback(self):
        configured = [{"urls": "stun:stun.example.com:3478"}]
        result = self._post_start(configured, {"enableDefaultIceServers": True})
        self.assertEqual(result["iceConfig"], {"iceServers": configured})


class TestStartFileUploadUrl(unittest.TestCase):
    """Tests for the fileUploadUrl the /start response advertises so clients
    never have to reconstruct the uploads route themselves.
    """

    def _post_start(self, body: dict, storage) -> dict:
        app = FastAPI()
        args = argparse.Namespace(
            transport=None,
            ice_servers=[],
            ws_auth="none",
            host="localhost",
            port=7860,
        )
        _setup_unified_start_route(app, args, {})
        with (
            patch("pipecat.runner.run._transport_routes_enabled", return_value=True),
            patch("pipecat.runner.run.RUNNER_FILE_STORAGE", storage),
        ):
            response = TestClient(app).post("/start", json=body)
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_webrtc_advertises_the_session_scoped_route(self):
        result = self._post_start({"transport": "webrtc"}, MagicMock())
        self.assertEqual(result["fileUploadUrl"], f"/sessions/{result['sessionId']}/files")

    def test_webrtc_omits_the_url_when_uploads_are_disabled(self):
        result = self._post_start({"transport": "webrtc"}, None)
        self.assertNotIn("fileUploadUrl", result)

    def test_websocket_advertises_the_flat_route(self):
        # The websocket /start sessionId is never registered (the bot mints
        # its own at connect time), so the session-scoped route would 404.
        result = self._post_start({"transport": "websocket"}, MagicMock())
        self.assertEqual(result["fileUploadUrl"], "/files")

    def test_telephony_advertises_nothing(self):
        result = self._post_start({"transport": "twilio"}, MagicMock())
        self.assertNotIn("fileUploadUrl", result)


class TestStatusTransports(unittest.TestCase):
    """GET /status reports only the transports /start would accept."""

    def _status_transports(self, transport=None):
        app = FastAPI()
        _setup_unified_start_route(app, argparse.Namespace(transport=transport, ice_servers=[]), {})
        response = TestClient(app).get("/status")
        self.assertEqual(response.status_code, 200)
        return response.json()["transports"]

    def test_status_filters_out_disabled_transports(self):
        with patch(
            "pipecat.runner.run._transport_routes_enabled",
            side_effect=lambda transport: transport in ("webrtc", "daily"),
        ):
            self.assertEqual(self._status_transports(), ["webrtc", "daily"])

    def test_status_lists_all_transports_when_enabled(self):
        with patch("pipecat.runner.run._transport_routes_enabled", return_value=True):
            transports = self._status_transports()

        self.assertIn("webrtc", transports)
        self.assertIn("twilio", transports)
        self.assertIn("sip", transports)

    def test_status_with_t_reports_only_that_transport(self):
        with patch("pipecat.runner.run._transport_routes_enabled", return_value=True):
            self.assertEqual(self._status_transports("daily"), ["daily"])

    def test_status_with_t_reports_nothing_when_its_routes_are_disabled(self):
        with patch("pipecat.runner.run._transport_routes_enabled", return_value=False):
            self.assertEqual(self._status_transports("daily"), [])


if __name__ == "__main__":
    unittest.main()
