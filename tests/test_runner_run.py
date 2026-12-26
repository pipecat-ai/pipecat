#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import base64
import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel
from starlette.testclient import WebSocketDisconnect

from pipecat.runner import run
from pipecat.runner.types import RunnerArguments, SIPRunnerArguments, WebSocketRunnerArguments
from pipecat.transports.daily.utils import DailySIPClientObject

try:
    import jwt as _jwt  # noqa: F401
    from livekit import api as _livekit_api  # noqa: F401

    LIVEKIT_AVAILABLE = True
except ImportError:
    LIVEKIT_AVAILABLE = False


# The route dependency groups the runner checks, e.g. "daily" or "telephony".
ROUTE_GROUPS = tuple(run.TRANSPORT_ROUTE_DEPENDENCIES)

# A module that can't be imported, to make a transport unavailable.
MISSING_MODULE = "pipecat_test_missing_module"

# Prefixes of the environment the runner reads, cleared so a developer's .env doesn't leak in.
RUNNER_ENV_PREFIXES = ("DAILY_", "LIVEKIT_", "PIPECAT_", "SIP_")

ALL_TRANSPORTS = [
    "webrtc",
    "daily",
    "livekit",
    "twilio",
    "telnyx",
    "plivo",
    "exotel",
    "amazon_connect",
    "websocket",
    "moq",
    "sip",
]


@dataclass
class IceServer:
    urls: str | list[str]
    username: str | None = None
    credential: str | None = None


def fake_smallwebrtc_modules(handler_kwargs: list) -> dict[str, Any]:
    """Stand-in smallwebrtc modules, so WebRTC routes can be set up without aiortc.

    Args:
        handler_kwargs: Collects the keyword arguments each
            ``SmallWebRTCRequestHandler`` is constructed with.

    Returns:
        Module map to put in ``sys.modules``.
    """
    connection_module = types.ModuleType("pipecat.transports.smallwebrtc.connection")
    connection_module.SmallWebRTCConnection = MagicMock()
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


@contextlib.contextmanager
def modules_replaced(modules: dict[str, Any]) -> Iterator[None]:
    """Put modules in ``sys.modules``, restoring only those names afterwards.

    A ``None`` entry makes the module unimportable.
    """
    saved = {name: sys.modules[name] for name in modules if name in sys.modules}
    sys.modules.update(modules)
    try:
        yield
    finally:
        for name in modules:
            if name in saved:
                sys.modules[name] = saved[name]
            else:
                sys.modules.pop(name, None)


def bot_module(
    bot: Callable[..., Any] | None = None, create_file_storage: Callable[[], Any] | None = None
) -> types.ModuleType:
    """A bot file, as the runner finds it in ``__main__``."""
    module = types.ModuleType("bot")
    module.bot = bot or AsyncMock()
    if create_file_storage is not None:
        module.create_file_storage = create_file_storage
    return module


def storage_factory(storage: Any) -> Callable[[], Any]:
    """A bot file's ``create_file_storage()`` returning the given backend."""
    return lambda: storage


def wait_until(condition: Callable[[], bool], timeout: float = 5.0):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting for the condition")
        time.sleep(0.01)


# The SIP client Daily provisions for a session without an account.
DAILY_SIP_CLIENT = DailySIPClientObject(
    username="pipecat-abcd1234",
    domain="mydomain.sip-us.daily.co",
    sip_uri="sip:pipecat-abcd1234@mydomain.sip-us.daily.co",
    password="s3cretpass12",
    expires_at="2026-09-18T12:00:00.000Z",
)

# How long a fake transferred call lasts unless its wait is cancelled.
CARRIED_CALL_SECS = 10.0


class CallTransfers:
    """Stands in for the SIP transport's ``wait_for_call_transfers()``.

    ``events`` records ``"wait"`` when the wait starts, and ``"ended"`` when
    it is cancelled.

    Args:
        carrying: Whether a transferred call keeps the wait going until it
            is cancelled. The call gives up after ``CARRIED_CALL_SECS`` so a
            wait nothing cancels fails the test rather than hanging it.
    """

    def __init__(self, carrying: bool = False):
        self.events: list[str] = []
        self.carrying = carrying
        self.calls: list[dict] = []

    async def wait_for_call_transfers(self, **kwargs):
        self.calls.append(kwargs)
        self.events.append("wait")
        if not self.carrying:
            return
        try:
            await asyncio.wait_for(asyncio.Event().wait(), CARRIED_CALL_SECS)
        except asyncio.CancelledError:
            self.events.append("ended")
            raise


@dataclass
class Runner:
    """The development runner after ``main()``, with what it was given."""

    app: FastAPI
    bot: Any
    logger: MagicMock
    server: MagicMock
    stdout: Any
    webrtc_handlers: list[dict] = field(default_factory=list)

    @property
    def output(self) -> str:
        return self.stdout.getvalue()

    def client(self) -> TestClient:
        return TestClient(self.app)


@contextlib.contextmanager
def runner(
    *argv: str,
    enabled: Iterable[str] | None = ROUTE_GROUPS,
    module: types.ModuleType | None = None,
    env: dict[str, str] | None = None,
    stdout: Any = None,
    stderr: Any = None,
) -> Iterator[Runner]:
    """Run the development runner's ``main()`` without starting the server.

    Args:
        *argv: Command-line arguments.
        enabled: Route dependency groups whose modules are importable, the rest
            are not. ``None`` keeps the real dependencies.
        module: The bot file. Defaults to one whose ``bot`` is an ``AsyncMock``.
        env: Environment variables to set.
        stdout: Stream for ``sys.stdout``. Defaults to a ``StringIO``.
        stderr: Stream for ``sys.stderr``, if it should be replaced.
    """
    module = module or bot_module()
    handler_kwargs: list[dict] = []
    stdout = io.StringIO() if stdout is None else stdout
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ))
        for name in [name for name in os.environ if name.startswith(RUNNER_ENV_PREFIXES)]:
            del os.environ[name]
        os.environ.update(env or {})
        if enabled is not None:
            enabled = set(enabled)
            dependencies = {
                group: () if group in enabled else (MISSING_MODULE,) for group in ROUTE_GROUPS
            }
            stack.enter_context(patch.dict(run.TRANSPORT_ROUTE_DEPENDENCIES, dependencies))
        stack.enter_context(
            modules_replaced({"__main__": module, **fake_smallwebrtc_modules(handler_kwargs)})
        )
        # main() sets these module globals; patching restores them afterwards.
        stack.enter_context(patch.object(run, "app", FastAPI()))
        stack.enter_context(patch.object(run, "RUNNER_FILE_STORAGE", None))
        stack.enter_context(patch.object(run, "RUNNER_DOWNLOADS_FOLDER", None))
        stack.enter_context(patch.object(run, "RUNNER_HOST", "localhost"))
        stack.enter_context(patch.object(run, "RUNNER_PORT", 7860))
        logger = stack.enter_context(patch.object(run, "logger"))
        server = stack.enter_context(patch.object(run.uvicorn, "run"))
        stack.enter_context(patch.object(sys, "argv", ["bot.py", *argv]))
        stack.enter_context(patch.object(sys, "stdout", stdout))
        if stderr is not None:
            stack.enter_context(patch.object(sys, "stderr", stderr))
        run.main()
        yield Runner(
            app=run.app,
            bot=getattr(module, "bot", None),
            logger=logger,
            server=server,
            stdout=stdout,
            webrtc_handlers=handler_kwargs,
        )


def route_paths(app: FastAPI) -> set[str]:
    return {getattr(route, "path", "") for route in app.routes}


class TestTransportRoutes(unittest.TestCase):
    """Each transport's routes exist only when its dependencies are installed."""

    def test_each_transport_needs_its_modules(self):
        telephony = ["twilio", "telnyx", "plivo", "exotel", "amazon_connect", "websocket"]
        cases = {
            "daily": ["daily"],
            "aiortc": ["webrtc"],
            "livekit.api": ["livekit"],
            "websockets": telephony,
            "moq": ["moq"],
            "baresip": ["sip"],
        }
        with runner(enabled=None) as r, r.client() as client:
            available = client.get("/status").json()["transports"]
            for module, transports in cases.items():
                with self.subTest(module=module), modules_replaced({module: None}):
                    status = client.get("/status").json()["transports"]
                self.assertEqual(status, [t for t in available if t not in transports])

    def test_a_transport_needs_every_one_of_its_modules(self):
        dependencies = {"websocket": ("json", MISSING_MODULE), "daily": ("json", "os")}
        with (
            runner(enabled=None) as r,
            patch.dict(run.TRANSPORT_ROUTE_DEPENDENCIES, dependencies),
            r.client() as client,
        ):
            status = client.get("/status").json()["transports"]
        self.assertNotIn("websocket", status)
        self.assertIn("daily", status)

    def test_telephony_providers_share_the_telephony_dependencies(self):
        with runner(enabled={"websocket"}) as r, r.client() as client:
            self.assertEqual(client.get("/status").json()["transports"], ["websocket"])
        with runner(enabled={"telephony"}) as r, r.client() as client:
            self.assertEqual(
                client.get("/status").json()["transports"],
                ["twilio", "telnyx", "plivo", "exotel", "amazon_connect"],
            )

    def test_webrtc_routes_are_skipped_when_aiortc_is_missing(self):
        """WebRTC routes should be optional when the webrtc extra is not installed."""
        with runner(enabled=set(ROUTE_GROUPS) - {"webrtc"}) as r:
            self.assertNotIn("/api/offer", route_paths(r.app))
            self.assertEqual(r.webrtc_handlers, [])
            r.logger.info.assert_not_called()

    def test_webrtc_routes_are_registered_when_webrtc_is_available(self):
        with runner() as r:
            paths = route_paths(r.app)
        self.assertIn("/api/offer", paths)
        self.assertIn("/files/{filename:path}", paths)

    def test_download_file_404s_when_downloads_folder_unconfigured(self):
        """GET /files/<name> 404s cleanly, rather than 500ing on a stale attribute name."""
        with runner() as r, r.client() as client:
            response = client.get("/files/report.txt")

        self.assertEqual(response.status_code, 404)

    def test_download_file_serves_file_from_downloads_folder(self):
        """GET /files/<name> serves the file when a downloads folder is configured."""
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "report.txt").write_text("hello")

            with runner("--downloads-folder", tmpdir) as r, r.client() as client:
                response = client.get("/files/report.txt")

            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.text, "hello")

    def test_webrtc_handler_gets_no_ice_servers_when_unconfigured(self):
        """The bot peer keeps its previous behaviour when nothing is configured."""
        with runner() as r:
            self.assertIsNone(r.webrtc_handlers[0]["ice_servers"])

    def test_webrtc_handler_gets_the_configured_ice_servers(self):
        """Configured STUN and TURN servers must reach the bot's peer connection."""
        turn = '{"urls": "turn:turn.example.com:3478", "username": "user", "credential": "secret"}'
        with runner("--ice-servers", "stun:stun.l.google.com:19302", turn) as r:
            self.assertEqual(
                r.webrtc_handlers[0]["ice_servers"],
                [
                    IceServer(urls="stun:stun.l.google.com:19302"),
                    IceServer(
                        urls="turn:turn.example.com:3478", username="user", credential="secret"
                    ),
                ],
            )

    def test_websocket_routes_are_skipped_when_websocket_is_missing(self):
        """Plain WebSocket routes should be optional."""
        with runner(enabled=set(ROUTE_GROUPS) - {"websocket"}) as r:
            self.assertNotIn("/ws-client", route_paths(r.app))

    def test_websocket_routes_are_registered_when_websocket_is_available(self):
        with runner() as r:
            self.assertIn("/ws-client", route_paths(r.app))

    def test_telephony_routes_are_skipped_when_websocket_is_missing(self):
        """Telephony WebSocket routes should be optional."""
        with runner(enabled=set(ROUTE_GROUPS) - {"telephony"}) as r:
            self.assertNotIn("/ws", route_paths(r.app))

    def test_telephony_routes_are_registered_when_websocket_is_available(self):
        with runner() as r:
            self.assertIn("/ws", route_paths(r.app))

    def test_selected_telephony_transport_serves_the_provider_webhook(self):
        with runner("-t", "twilio", "-x", "example.ngrok.io") as r, r.client() as client:
            response = client.post("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn('<Stream url="wss://example.ngrok.io/ws">', response.text)

    def test_daily_routes_are_skipped_when_daily_is_missing(self):
        with runner(enabled=set(ROUTE_GROUPS) - {"daily"}) as r:
            paths = route_paths(r.app)
        self.assertNotIn("/daily", paths)
        self.assertNotIn("/daily-dialin-webhook", paths)

    def test_daily_routes_are_registered_when_daily_is_available(self):
        with runner("-t", "daily", "--no-dialin") as r:
            paths = route_paths(r.app)
        self.assertIn("/daily", paths)
        self.assertNotIn("/daily-dialin-webhook", paths)

    def test_daily_dialin_webhook_answers_when_enabled(self):
        with runner("-t", "daily", "--dialin") as r, r.client() as client:
            response = client.post("/daily-dialin-webhook", json={"test": True})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "OK"})
        r.bot.assert_not_called()


class TestSIPRoutes(unittest.TestCase):
    """The SIP trunk webhook and /start with transport "sip"."""

    SIP_CLIENT = {
        "username": "trunk-0a1b2c3d-9f8e7d6c5b4a3f2e",
        "password": "per-call-secret",
        "domain": "acme.sip-us.daily.co",
        "transport": "udp",
    }

    def notification(self, **overrides):
        return {
            "event": "sip_trunk.incoming",
            "trunk": {"id": "trunk-1", "trunk_name": "support"},
            "sip_client": self.SIP_CLIENT,
            "call": {"sipCallIdHeader": "call-abc", "From": "+15550001", "To": "sip:x"},
            "domain": "acme",
            **overrides,
        }

    def test_trunk_webhook_is_skipped_when_sip_is_missing(self):
        with runner("-t", "sip", enabled=set(ROUTE_GROUPS) - {"sip"}) as r:
            self.assertNotIn("/daily-sip-trunk-webhook", route_paths(r.app))

    def test_trunk_webhook_is_registered(self):
        with runner("-t", "sip") as r:
            self.assertIn("/daily-sip-trunk-webhook", route_paths(r.app))

    def test_trunk_webhook_rejects_non_json(self):
        with runner("-t", "sip") as r, r.client() as client:
            response = client.post(
                "/daily-sip-trunk-webhook",
                content="not json",
                headers={"Content-Type": "application/json"},
            )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"], "Invalid JSON payload")
        r.bot.assert_not_called()

    def test_trunk_webhook_acknowledges_the_test_probe_without_starting(self):
        with runner("-t", "sip") as r, r.client() as client:
            response = client.post(
                "/daily-sip-trunk-webhook", json={"event": "sip_trunk.test", "timestamp": 1}
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "OK"})
        r.bot.assert_not_called()

    def test_trunk_webhook_never_falls_back_to_the_environment_account(self):
        env = {"SIP_USER": "1001", "SIP_PASS": "secret", "SIP_DOMAIN": "sip.example.com"}
        with runner("-t", "sip", env=env) as r, r.client() as client:
            for body in (
                self.notification(sip_client=None),
                self.notification(sip_client={"username": "u", "domain": "d"}),
                self.notification(call={}),
            ):
                with self.subTest(body=body):
                    response = client.post("/daily-sip-trunk-webhook", json=body)
                    self.assertEqual(response.status_code, 400)
                    self.assertIn("sip_client", response.json()["detail"])
        r.bot.assert_not_called()

    def test_trunk_webhook_starts_the_bot_on_the_notified_account(self):
        notification = self.notification()
        with runner("-t", "sip") as r, r.client() as client:
            response = client.post("/daily-sip-trunk-webhook", json=notification)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "OK", "sessionId": "call-abc"})
        r.bot.assert_called_once()
        runner_args = r.bot.call_args.args[0]
        self.assertIsInstance(runner_args, SIPRunnerArguments)
        self.assertEqual(runner_args.user, self.SIP_CLIENT["username"])
        self.assertEqual(runner_args.password, "per-call-secret")
        self.assertEqual(runner_args.domain, "acme.sip-us.daily.co")
        self.assertEqual(runner_args.transport, "udp")
        self.assertEqual(runner_args.body, notification)
        self.assertEqual(runner_args.session_id, "call-abc")
        self.assertFalse(runner_args.handle_sigint)

    def test_start_sip_starts_the_bot_from_the_body_account(self):
        with runner() as r, r.client() as client:
            response = client.post(
                "/start", json={"transport": "sip", "body": {"sip_client": self.SIP_CLIENT}}
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn("sessionId", response.json())
        r.bot.assert_called_once()
        runner_args = r.bot.call_args.args[0]
        self.assertIsInstance(runner_args, SIPRunnerArguments)
        self.assertEqual(runner_args.user, self.SIP_CLIENT["username"])
        self.assertEqual(runner_args.body, {"sip_client": self.SIP_CLIENT})
        self.assertEqual(runner_args.session_id, response.json()["sessionId"])

    def test_start_sip_without_any_account_is_a_400(self):
        with (
            runner() as r,
            patch("pipecat.runner.sip.DailyRESTHelper") as helper_cls,
            r.client() as client,
        ):
            response = client.post("/start", json={"transport": "sip"})

        self.assertEqual(response.status_code, 400)
        self.assertIn("SIP account", response.json()["detail"])
        helper_cls.assert_not_called()
        r.bot.assert_not_called()

    def test_start_sip_is_rejected_by_a_daily_only_server(self):
        with runner("-t", "daily") as r, r.client() as client:
            response = client.post(
                "/start", json={"transport": "sip", "body": {"sip_client": self.SIP_CLIENT}}
            )
        self.assertEqual(response.status_code, 400)
        self.assertIn("not allowed", response.json()["detail"])
        r.bot.assert_not_called()

    def test_sessions_wait_for_transferred_calls_leaving_signals_to_uvicorn(self):
        for route, expected in SIP_SESSION_ROUTES:
            with self.subTest(route=route):
                transfers = CallTransfers()
                events = self.run_sip_session(route, transfers, until=expected)

                self.assertEqual(events, [*expected, "server down"])
                self.assertEqual(transfers.calls, [{"handle_signals": False}])

    def test_the_servers_shutdown_ends_the_waits_for_transferred_calls(self):
        for route, expected in SIP_SESSION_ROUTES:
            with self.subTest(route=route):
                transfers = CallTransfers(carrying=True)
                events = self.run_sip_session(route, transfers, until=["bot", "wait"])

                # A provisioned client is deleted once the call has ended.
                self.assertEqual(events, ["bot", "wait", "ended", *expected[2:], "server down"])
                self.assertEqual(transfers.calls, [{"handle_signals": False}])

    def run_sip_session(self, route: str, transfers: CallTransfers, until: list[str]) -> list[str]:
        """Start a bot session on ``route``, then stop the server once ``until`` has happened.

        ``/start`` gets no account, so it provisions a Daily SIP client.

        Returns:
            ``transfers.events``, with the bot, the deletion of a provisioned
            client and the server's shutdown also recorded.
        """
        if route == "/start":
            body = {"transport": "sip"}
        else:
            body = self.notification()
        events = transfers.events
        bot = AsyncMock(side_effect=lambda runner_args: events.append("bot"))
        with (
            runner("-t", "sip", module=bot_module(bot=bot), env={"DAILY_API_KEY": "key"}) as r,
            patch("pipecat.runner.sip.DailyRESTHelper") as helper_cls,
            patch(
                "pipecat.transports.sip.transport.wait_for_call_transfers",
                transfers.wait_for_call_transfers,
            ),
        ):
            helper = helper_cls.return_value
            helper.create_sip_client = AsyncMock(return_value=DAILY_SIP_CLIENT)
            helper.delete_sip_client = AsyncMock(
                side_effect=lambda username: events.append("cleanup")
            )
            lifespan = r.app.router.lifespan_context

            @contextlib.asynccontextmanager
            async def recorded_lifespan(app):
                async with lifespan(app):
                    yield
                events.append("server down")

            r.app.router.lifespan_context = recorded_lifespan
            with r.client() as client:
                self.assertEqual(client.post(route, json=body).status_code, 200)
                wait_until(lambda: events == until)
        return events


# Each route that starts a SIP bot session, and what the session does after the bot:
# /start deletes the SIP client it provisioned.
SIP_SESSION_ROUTES = (
    ("/daily-sip-trunk-webhook", ["bot", "wait"]),
    ("/start", ["bot", "wait", "cleanup"]),
)


class TestStartupMessage(unittest.TestCase):
    def test_sip_lists_start_and_the_trunk_webhook(self):
        with runner("-t", "sip") as r:
            output = r.output
        self.assertIn("Bot ready! (SIP)", output)
        self.assertIn("POST http://localhost:7860/start", output)
        self.assertIn("http://localhost:7860/daily-sip-trunk-webhook", output)

        with runner("-t", "sip", enabled=set(ROUTE_GROUPS) - {"sip"}) as r:
            self.assertIn("SIP disabled", r.output)

    def test_all_transports_shows_open_url_and_transport_status(self):
        with runner(enabled={"telephony", "websocket"}) as r:
            output = r.output

        self.assertIn(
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
            output,
        )

    def test_all_transports_omits_disabled_status_when_all_enabled(self):
        with runner() as r:
            output = r.output

        self.assertIn(
            (
                "\n"
                "🚀 Bot ready!\n"
                "   → Open: http://localhost:7860\n"
                "   → Enabled transports: daily, livekit, webrtc, telephony, websocket, moq, sip\n"
                "   → Allowed origins: all (no restriction)\n"
                "\n"
            ),
            output,
        )

    def test_webrtc_uses_root_open_url(self):
        with runner("-t", "webrtc") as r:
            output = r.output

        self.assertIn("   → Open: http://localhost:7860\n", output)
        self.assertNotIn("7860/client", output)

    def test_daily_uses_root_open_url(self):
        with runner("-t", "daily", "--no-dialin") as r:
            output = r.output

        self.assertIn("   → Open: http://localhost:7860\n", output)
        self.assertNotIn("/daily in your browser", output)

    def test_loopback_host_prints_no_mobile_link(self):
        with runner("-t", "webrtc", "--host", "127.0.0.1") as r:
            self.assertNotIn("Mobile", r.output)

    def test_network_host_prints_mobile_link_and_qr(self):
        with runner("-t", "webrtc", "--host", "192.168.1.20") as r:
            output = r.output

        self.assertIn("   → Mobile: pipecat://connect?url=http://192.168.1.20:7860\n", output)
        self.assertIn("▄", output)

    def test_all_interfaces_uses_lan_address(self):
        with patch("pipecat.runner.run.socket.socket") as socket_factory:
            sock = socket_factory.return_value.__enter__.return_value
            sock.getsockname.return_value = ("10.0.0.5", 50000)
            with runner("--host", "0.0.0.0") as r:
                output = r.output

        self.assertIn("   → Mobile: pipecat://connect?url=http://10.0.0.5:7860\n", output)

    def test_daily_mobile_link_names_no_transport(self):
        with runner("-t", "daily", "--no-dialin", "--host", "192.168.1.20") as r:
            output = r.output

        self.assertIn("   → Mobile: pipecat://connect?url=http://192.168.1.20:7860\n", output)

    def test_telephony_keeps_provider_endpoint_details(self):
        with runner("-t", "twilio", "-x", "example.ngrok.io") as r:
            output = r.output

        self.assertIn("   → Open: http://localhost:7860\n", output)
        self.assertIn("   → XML webhook: http://localhost:7860/\n", output)
        self.assertIn("   → WebSocket:   ws://localhost:7860/ws\n", output)


class TestStartRoute(unittest.TestCase):
    def test_start_rejects_disabled_transport_before_running_bot(self):
        with runner(enabled=set(ROUTE_GROUPS) - {"daily"}) as r, r.client() as client:
            response = client.post("/start", json={"transport": "daily"})

        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.json()["detail"],
            (
                "Transport 'daily' is disabled in this runner environment. "
                "Check the startup banner for enabled transports."
            ),
        )
        r.bot.assert_not_called()


class TestFileUploadsRoute(unittest.TestCase):
    """POST /files must always be registered so an unconfigured uploads folder
    fails with a clear 503 from the handler itself, rather than 404ing on the
    exact path and falling through to Starlette's redirect_slashes, which
    (because GET /files/{filename:path} also matches the slash-appended
    path) turns into a confusing 307 followed by a 405.
    """

    def test_registers_the_route_even_without_storage_configured(self):
        with runner() as r:
            self.assertIn("/files", route_paths(r.app))

    def test_returns_503_directly_when_storage_not_configured(self):
        with runner() as r, TestClient(r.app, follow_redirects=False) as client:
            response = client.post("/files", files={"file": ("a.txt", b"hi")})

        self.assertEqual(response.status_code, 503)

    def test_saves_file_when_storage_is_configured(self):
        fake_storage = MagicMock()
        fake_storage.save = AsyncMock(return_value="pipecat:abc123")
        module = bot_module(create_file_storage=storage_factory(fake_storage))

        with runner(module=module) as r, r.client() as client:
            response = client.post("/files", files={"file": ("a.txt", b"hello")})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["source"], {"type": "url", "url": "pipecat:abc123"})

    def test_storage_save_failure_returns_clean_500(self):
        """A backend-specific save error (not just OSError) becomes a clean 500."""
        fake_storage = MagicMock()
        fake_storage.save = AsyncMock(side_effect=RuntimeError("AccessDenied: no PutObject"))
        module = bot_module(create_file_storage=storage_factory(fake_storage))

        with runner(module=module) as r, r.client() as client:
            response = client.post("/files", files={"file": ("a.txt", b"hello")})

        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["detail"], "Failed to save file")


class TestFileStorage(unittest.TestCase):
    """The uploads backend comes from the bot module's ``create_file_storage()``
    when it defines one, falling back to ``-u/--uploads-folder`` local storage."""

    def start_bot(self, *argv: str, module: types.ModuleType) -> RunnerArguments:
        """Start a Daily session and return the arguments the bot got."""
        with runner(*argv, module=module) as r, r.client() as client:
            response = client.post("/start", json={"transport": "daily"})
        self.assertEqual(response.status_code, 200)
        return r.bot.call_args.args[0]

    def test_bot_module_factory_wins_over_the_uploads_folder_flag(self):
        fake_storage = MagicMock()
        module = bot_module(create_file_storage=storage_factory(fake_storage))

        runner_args = self.start_bot("-u", "/tmp/uploads", module=module)

        self.assertIs(runner_args.file_storage, fake_storage)

    def test_factory_returning_none_disables_uploads_despite_the_flag(self):
        module = bot_module(create_file_storage=storage_factory(None))

        runner_args = self.start_bot("-u", "/tmp/uploads", module=module)

        self.assertIsNone(runner_args.file_storage)

    def test_uploads_folder_flag_backs_uploads_with_local_storage(self):
        from pipecat.utils.file_storage import LocalFileStorage

        with tempfile.TemporaryDirectory() as uploads_folder:
            runner_args = self.start_bot("-u", uploads_folder, module=bot_module())

        self.assertIsInstance(runner_args.file_storage, LocalFileStorage)

    def test_no_factory_and_no_flag_disables_uploads(self):
        # No bot in __main__ nor in the working directory.
        with (
            tempfile.TemporaryDirectory() as empty_dir,
            contextlib.chdir(empty_dir),
            runner(module=types.ModuleType("__main__")) as r,
            r.client() as client,
        ):
            response = client.post("/files", files={"file": ("a.txt", b"hi")})

        self.assertEqual(response.status_code, 503)

    def test_async_factory_is_rejected_loudly(self):
        async def create_file_storage():
            return MagicMock()

        module = bot_module(create_file_storage=create_file_storage)
        with self.assertRaises(TypeError):
            with runner(module=module):
                pass


class TestSessionScopedUploads(unittest.TestCase):
    """POST /sessions/{session_id}/files mirrors Pipecat Cloud's session-scoped
    routes; a session's uploads are tracked and deleted when the session ends.
    """

    def test_unknown_session_404s(self):
        fake_storage = MagicMock()
        module = bot_module(create_file_storage=storage_factory(fake_storage))
        with runner(module=module) as r, r.client() as client:
            response = client.post("/sessions/nope/files", files={"file": ("a.txt", b"hi")})

        self.assertEqual(response.status_code, 404)
        fake_storage.save.assert_not_called()

    def test_active_session_upload_is_saved(self):
        fake_storage = MagicMock()
        fake_storage.save = AsyncMock(return_value="pipecat:abc123")
        module = bot_module(create_file_storage=storage_factory(fake_storage))

        with runner(module=module) as r, r.client() as client:
            session_id = client.post("/start", json={"transport": "webrtc"}).json()["sessionId"]
            response = client.post(
                f"/sessions/{session_id}/files", files={"file": ("a.txt", b"hi")}
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["source"], {"type": "url", "url": "pipecat:abc123"})

    def test_session_files_route_wins_over_webrtc_session_proxy(self):
        """The upload route answers before the catch-all
        /sessions/{session_id}/{path:path} proxy, or uploads would get
        swallowed by the proxy's 200 stub."""
        with runner() as r, r.client() as client:
            session_id = client.post("/start", json={"transport": "webrtc"}).json()["sessionId"]
            response = client.post(
                f"/sessions/{session_id}/files", files={"file": ("a.txt", b"hi")}
            )

        # The upload handler answers (503: storage unconfigured), not the proxy (200).
        self.assertEqual(response.status_code, 503)


class TestBotSessionCleanup(unittest.TestCase):
    """A session's uploads are deleted, and its routes closed, when its bot ends."""

    def setUp(self):
        self.release = threading.Event()
        self.session_ids: list[str] = []
        self.storage = MagicMock()
        self.storage.save = AsyncMock(side_effect=lambda name, _: f"pipecat:{name}")
        self.storage.delete = AsyncMock()

    def module(self, error: Exception | None = None) -> types.ModuleType:
        async def run_bot():
            while not self.release.is_set():
                await asyncio.sleep(0.01)
            if error:
                raise error

        def bot(runner_args):
            self.session_ids.append(runner_args.session_id)
            return run_bot()

        return bot_module(bot=bot, create_file_storage=storage_factory(self.storage))

    def start_session(self, client: TestClient) -> str:
        """Start a Daily session, without a room, and return its uploads route."""
        self.assertEqual(client.post("/start", json={"transport": "daily"}).status_code, 200)
        return f"/sessions/{self.session_ids[-1]}/files"

    def upload(self, client: TestClient, path: str, name: str) -> int:
        return client.post(path, files={"file": (name, b"hi")}).status_code

    def test_session_end_deletes_uploads_and_releases_session(self):
        with runner(module=self.module()) as r, r.client() as client:
            files = self.start_session(client)
            # The flat upload goes first: had it been tracked, it would be deleted first.
            self.assertEqual(self.upload(client, "/files", "flat.txt"), 200)
            self.assertEqual(self.upload(client, files, "a.txt"), 200)
            self.assertEqual(self.upload(client, files, "b.txt"), 200)

            self.release.set()
            wait_until(lambda: self.storage.delete.await_count >= 2)

            self.assertEqual(self.upload(client, files, "c.txt"), 404)

        deleted = [call.args[0] for call in self.storage.delete.await_args_list]
        self.assertEqual(deleted, ["pipecat:a.txt", "pipecat:b.txt"])

    def test_cleanup_runs_even_when_the_bot_raises(self):
        with runner(module=self.module(RuntimeError("boom"))) as r, r.client() as client:
            files = self.start_session(client)
            self.assertEqual(self.upload(client, files, "a.txt"), 200)

            self.release.set()
            wait_until(lambda: self.storage.delete.await_count >= 1)

            self.assertEqual(self.upload(client, files, "b.txt"), 404)

        self.storage.delete.assert_awaited_once_with("pipecat:a.txt")

    def test_delete_failure_is_swallowed(self):
        """A backend delete error must not stop the session's other deletions."""
        self.storage.delete = AsyncMock(side_effect=[RuntimeError("AccessDenied"), None])
        with runner(module=self.module()) as r, r.client() as client:
            files = self.start_session(client)
            self.assertEqual(self.upload(client, files, "a.txt"), 200)
            self.assertEqual(self.upload(client, files, "b.txt"), 200)

            self.release.set()
            wait_until(lambda: self.storage.delete.await_count >= 2)

        deleted = [call.args[0] for call in self.storage.delete.await_args_list]
        self.assertEqual(deleted, ["pipecat:a.txt", "pipecat:b.txt"])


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
    """The HMAC WebSocket session tokens /start hands out with ``--ws-auth token``."""

    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.runner = stack.enter_context(runner("--ws-auth", "token"))
        self.client = stack.enter_context(self.runner.client())

    def token(self) -> str:
        return self.client.post("/start", json={"transport": "websocket"}).json()["token"]

    def assert_accepted(self, url: str, **kwargs):
        self.runner.bot.reset_mock()
        with self.client.websocket_connect(url, **kwargs):
            pass
        self.runner.bot.assert_called_once()

    def assert_rejected(self, url: str, **kwargs):
        with self.assertRaises(WebSocketDisconnect) as cm:
            with self.client.websocket_connect(url, **kwargs):
                pass
        self.assertEqual(cm.exception.code, 4003)

    def test_tokens_are_unique(self):
        self.assertNotEqual(self.token(), self.token())

    def test_fresh_token_is_accepted(self):
        self.assert_accepted(f"/ws-client?token={self.token()}")

    def test_replayed_token_is_rejected(self):
        token = self.token()
        self.assert_accepted(f"/ws-client?token={token}")
        self.assert_rejected(f"/ws-client?token={token}")

    def test_expired_token_is_rejected(self):
        with patch("pipecat.runner.run.time") as mock_time:
            mock_time.time.return_value = 1_000_000_000
            token = self.token()
            mock_time.time.return_value = 1_000_000_000 + 301
            self.assert_rejected(f"/ws-client?token={token}")

    def test_tampered_signature_is_rejected(self):
        payload, _ = self.token().rsplit(".", 1)
        self.assert_rejected(f"/ws-client?token={payload}.badsignature")

    def test_tampered_payload_is_rejected(self):
        _, sig = self.token().rsplit(".", 1)
        bad_payload = (
            base64.urlsafe_b64encode(json.dumps({"exp": 9_999_999_999}).encode())
            .decode()
            .rstrip("=")
        )
        self.assert_rejected(f"/ws-client?token={bad_payload}.{sig}")

    def test_malformed_token_without_a_dot_is_rejected(self):
        self.assert_rejected("/ws-client?token=nodothere")

    def test_malformed_token_with_bad_base64_is_rejected(self):
        self.assert_rejected("/ws-client?token=!!!.invalidsig")

    def test_token_is_read_from_the_authorization_bearer_header(self):
        self.assert_accepted("/ws-client", headers={"Authorization": f"Bearer {self.token()}"})

    def test_bearer_is_case_insensitive(self):
        self.assert_accepted("/ws-client", headers={"Authorization": f"BEARER {self.token()}"})

    def test_header_is_preferred_over_query_param(self):
        self.assert_accepted(
            "/ws-client?token=badtoken", headers={"Authorization": f"Bearer {self.token()}"}
        )

    def test_missing_token_is_rejected(self):
        self.assert_rejected("/ws-client")


class TestWsAuthRouteRegistration(unittest.TestCase):
    """Route registration tests for path-token WebSocket variants."""

    def test_websocket_routes_register_path_token_route(self):
        with runner("--ws-auth", "token") as r:
            paths = route_paths(r.app)

        self.assertIn("/ws-client", paths)
        self.assertIn("/ws-client/{token}", paths)

    def test_telephony_routes_register_path_token_route(self):
        with runner("--ws-auth", "token") as r:
            paths = route_paths(r.app)

        self.assertIn("/ws", paths)
        self.assertIn("/ws/{token}", paths)


class TestWsAuthStartEndpoint(unittest.TestCase):
    """Tests for /start returning HMAC tokens when ws_auth='token'."""

    def start(self, ws_auth: str, transport: str) -> tuple[dict, Runner]:
        with runner("--ws-auth", ws_auth) as r, r.client() as client:
            response = client.post("/start", json={"transport": transport})
            self.assertEqual(response.status_code, 200)
            result = response.json()
            # A returned token opens the session's WebSocket.
            if token := result.get("token"):
                path = "/ws-client" if transport == "websocket" else "/ws"
                with client.websocket_connect(f"{path}/{token}"):
                    pass
        return result, r

    def test_start_websocket_returns_none_when_auth_disabled(self):
        result, _ = self.start("none", "websocket")
        self.assertIsNone(result.get("token"))

    def test_start_websocket_returns_real_token_when_auth_enabled(self):
        result, r = self.start("token", "websocket")
        self.assertIsNotNone(result["token"])
        r.bot.assert_called_once()

    def test_start_telephony_omits_token_when_auth_disabled(self):
        result, _ = self.start("none", "twilio")
        self.assertNotIn("token", result)

    def test_start_telephony_returns_token_when_auth_enabled(self):
        result, r = self.start("token", "twilio")
        self.assertIsNotNone(result.get("token"))
        r.bot.assert_called_once()


class TestWsAuthConnectionBehavior(unittest.TestCase):
    """WebSocket connection tests verifying auth enforcement at the ASGI layer."""

    def connect(self, ws_auth: str, url: str, token: bool = False) -> Runner:
        """Connect to ``url``, formatted with a fresh token from /start."""
        with runner("--ws-auth", ws_auth) as r, r.client() as client:
            if token:
                start = client.post("/start", json={"transport": "websocket"})
                url = url.format(token=start.json()["token"])
            with client.websocket_connect(url):
                pass
        return r

    def assert_rejected(self, ws_auth: str, url: str):
        with self.assertRaises(WebSocketDisconnect) as cm:
            self.connect(ws_auth, url)
        self.assertEqual(cm.exception.code, 4003)

    # /ws-client (plain WebSocket)

    def test_plain_ws_rejects_without_token_when_auth_enabled(self):
        self.assert_rejected("token", "/ws-client")

    def test_plain_ws_rejects_invalid_token_in_query_param(self):
        self.assert_rejected("token", "/ws-client?token=badtoken")

    def test_plain_ws_accepts_valid_token_in_query_param(self):
        r = self.connect("token", "/ws-client?token={token}", token=True)
        self.assertEqual(r.bot.call_args.args[0].transport_type, "websocket")

    def test_plain_ws_accepts_valid_token_in_path(self):
        r = self.connect("token", "/ws-client/{token}", token=True)
        self.assertEqual(r.bot.call_args.args[0].transport_type, "websocket")

    def test_plain_ws_allows_any_connection_when_auth_disabled(self):
        r = self.connect("none", "/ws-client")
        self.assertEqual(r.bot.call_args.args[0].transport_type, "websocket")

    # /ws (telephony WebSocket)

    def test_telephony_ws_rejects_without_token_when_auth_enabled(self):
        self.assert_rejected("token", "/ws")

    def test_telephony_ws_accepts_valid_token_in_path(self):
        r = self.connect("token", "/ws/{token}", token=True)
        self.assertIsInstance(r.bot.call_args.args[0], WebSocketRunnerArguments)

    def test_telephony_ws_allows_any_connection_when_auth_disabled(self):
        r = self.connect("none", "/ws")
        self.assertIsInstance(r.bot.call_args.args[0], WebSocketRunnerArguments)


class TestRunnerBody(unittest.TestCase):
    """``--runner-body`` reaches WebSocket sessions, which have no /start body."""

    def telephony_bot_body(self, *argv: str) -> Any:
        with runner(*argv) as r, r.client() as client:
            with client.websocket_connect("/ws"):
                pass
        return r.bot.call_args.args[0].body

    def test_telephony_bot_gets_the_runner_body(self):
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            f.write("image_path: cat.jpg\n")
        self.addCleanup(os.unlink, f.name)

        body = self.telephony_bot_body("--runner-body", f.name)

        self.assertEqual(body, {"image_path": "cat.jpg"})

    def test_telephony_bot_without_a_runner_body(self):
        self.assertIsNone(self.telephony_bot_body())


class TestDeprecatedEvalTransportOption(unittest.TestCase):
    """``-t eval`` runs the dev runner's server like a run without ``-t``."""

    def test_eval_transport_runs_the_server(self):
        with runner("-t", "eval") as r, r.client() as client:
            transports = client.get("/status").json()["transports"]

        r.server.assert_called_once()
        self.assertEqual(transports, ALL_TRANSPORTS)


class TestRunnerOutputEncoding(unittest.TestCase):
    """The runner's startup output survives streams that can't encode it (Windows redirects)."""

    def test_main_prints_startup_output_to_a_cp1252_stdout(self):
        stdout = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
        stderr = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="backslashreplace")
        with runner(stdout=stdout, stderr=stderr):
            pass

        stdout.flush()
        output = stdout.buffer.getvalue().decode("utf-8")
        self.assertIn("ᓚᘏᗢ PIPECAT DEVELOPMENT RUNNER", output)
        self.assertIn("🚀 Bot ready!", output)
        self.assertEqual(stderr.encoding, "utf-8")
        self.assertEqual(stderr.errors, "backslashreplace")

    def test_utf8_streams_are_left_alone(self):
        class RecordingWrapper(io.TextIOWrapper):
            reconfigured = False

            def reconfigure(self, **kwargs):
                self.reconfigured = True
                super().reconfigure(**kwargs)

        stdout = RecordingWrapper(io.BytesIO(), encoding="utf-8", errors="replace")
        stderr = RecordingWrapper(io.BytesIO(), encoding="UTF8")
        with runner(stdout=stdout, stderr=stderr):
            pass

        self.assertFalse(stdout.reconfigured)
        self.assertFalse(stderr.reconfigured)

    def test_streams_that_are_not_text_wrappers_are_skipped(self):
        with runner(stdout=io.StringIO(), stderr=io.StringIO()) as r:
            pass

        r.server.assert_called_once()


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

    def connect(self, url: str, origin: str | None) -> Runner:
        headers = {"Origin": origin} if origin else {}
        with runner("--allowed-origins", "https://allowed.com") as r, r.client() as client:
            with client.websocket_connect(url, headers=headers):
                pass
        return r

    def assert_rejected(self, url: str, origin: str | None):
        with self.assertRaises(WebSocketDisconnect) as cm:
            self.connect(url, origin)
        self.assertEqual(cm.exception.code, 4003)

    # /ws-client (plain WebSocket)

    def test_plain_ws_rejects_disallowed_origin(self):
        self.assert_rejected("/ws-client", "https://evil.com")

    def test_plain_ws_rejects_missing_origin_when_origins_configured(self):
        self.assert_rejected("/ws-client", None)

    def test_plain_ws_accepts_allowed_origin(self):
        self.connect("/ws-client", "https://allowed.com").bot.assert_called_once()

    def test_plain_ws_allows_any_origin_when_origins_not_configured(self):
        with runner() as r, r.client() as client:
            with client.websocket_connect("/ws-client", headers={"Origin": "https://anyone.com"}):
                pass
        r.bot.assert_called_once()

    # /ws (telephony WebSocket)

    def test_telephony_ws_rejects_disallowed_origin(self):
        self.assert_rejected("/ws", "https://evil.com")

    def test_telephony_ws_accepts_allowed_origin(self):
        self.connect("/ws", "https://allowed.com").bot.assert_called_once()


class TestIceServers(unittest.TestCase):
    """``--ice-servers`` and ``PIPECAT_ICE_SERVERS``, as /start hands them to WebRTC clients."""

    def ice_config(self, *argv: str, env: dict[str, str] | None = None, **body) -> Any:
        with runner(*argv, env=env) as r, r.client() as client:
            response = client.post("/start", json={"transport": "webrtc", **body})
        self.assertEqual(response.status_code, 200)
        return response.json().get("iceConfig")

    def servers(self, *argv: str, env: dict[str, str] | None = None) -> list[dict]:
        return self.ice_config(*argv, env=env)["iceServers"]

    def assert_rejected(self, *argv: str, env: dict[str, str] | None = None) -> str:
        """Assert the runner refuses to start, and return the error it logged."""
        with runner(*argv, env=env) as r:
            r.server.assert_not_called()
            r.logger.error.assert_called_once()
            return r.logger.error.call_args.args[0]

    def test_empty_input_yields_no_servers(self):
        for argv, env in (([], None), ([], {"PIPECAT_ICE_SERVERS": ""}), (["--ice-servers"], None)):
            with self.subTest(argv=argv, env=env):
                self.assertIsNone(self.ice_config(*argv, env=env))

    def test_cli_tokens_of_bare_urls(self):
        self.assertEqual(
            self.servers(
                "--ice-servers", "stun:stun.l.google.com:19302", "turn:turn.example.com:3478"
            ),
            [{"urls": "stun:stun.l.google.com:19302"}, {"urls": "turn:turn.example.com:3478"}],
        )

    def test_cli_token_of_json_object_keeps_credentials(self):
        self.assertEqual(
            self.servers(
                "--ice-servers",
                '{"urls": "turn:turn.example.com:3478", "username": "u", "credential": "p"}',
            ),
            [{"urls": "turn:turn.example.com:3478", "username": "u", "credential": "p"}],
        )

    def test_env_value_is_split_on_commas(self):
        env = {"PIPECAT_ICE_SERVERS": "stun:stun.l.google.com:19302, turn:turn.example.com:3478"}
        self.assertEqual(
            self.servers(env=env),
            [{"urls": "stun:stun.l.google.com:19302"}, {"urls": "turn:turn.example.com:3478"}],
        )

    def test_env_value_may_be_a_json_array(self):
        env = {
            "PIPECAT_ICE_SERVERS": (
                '[{"urls": ["turn:turn.example.com:3478"], "username": "u", "credential": "p"},'
                ' "stun:stun.l.google.com:19302"]'
            )
        }
        self.assertEqual(
            self.servers(env=env),
            [
                {"urls": ["turn:turn.example.com:3478"], "username": "u", "credential": "p"},
                {"urls": "stun:stun.l.google.com:19302"},
            ],
        )

    def test_null_credentials_are_dropped(self):
        env = {"PIPECAT_ICE_SERVERS": '{"urls": "stun:stun.example.com:3478", "username": null}'}
        self.assertEqual(self.servers(env=env), [{"urls": "stun:stun.example.com:3478"}])

    def test_entry_without_urls_is_rejected(self):
        self.assert_rejected(env={"PIPECAT_ICE_SERVERS": '{"username": "u", "credential": "p"}'})

    def test_unsupported_key_is_rejected(self):
        error = self.assert_rejected(
            env={"PIPECAT_ICE_SERVERS": '{"urls": "turn:turn.example.com:3478", "user": "u"}'}
        )
        self.assertIn("'user'", error)

    def test_malformed_json_is_rejected(self):
        for value in ('{"urls": ', '[{"urls": "turn:turn.example.com:3478"'):
            with self.subTest(value=value):
                self.assert_rejected(env={"PIPECAT_ICE_SERVERS": value})

    def test_json_scalar_is_rejected(self):
        self.assert_rejected(env={"PIPECAT_ICE_SERVERS": "[7]"})

    def test_no_ice_config_without_configuration_or_request_flag(self):
        self.assertIsNone(self.ice_config())

    def test_request_flag_still_returns_the_public_stun_fallback(self):
        self.assertEqual(
            self.ice_config(enableDefaultIceServers=True),
            {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        )

    def test_configured_servers_are_returned_to_the_client(self):
        configured = {"urls": "turn:turn.example.com:3478", "username": "u", "credential": "p"}
        self.assertEqual(
            self.ice_config("--ice-servers", json.dumps(configured)),
            {"iceServers": [configured]},
        )

    def test_configured_servers_take_precedence_over_the_fallback(self):
        self.assertEqual(
            self.ice_config(
                "--ice-servers", "stun:stun.example.com:3478", enableDefaultIceServers=True
            ),
            {"iceServers": [{"urls": "stun:stun.example.com:3478"}]},
        )


class TestStartFileUploadUrl(unittest.TestCase):
    """Tests for the fileUploadUrl the /start response advertises so clients
    never have to reconstruct the uploads route themselves.
    """

    def start(self, body: dict, storage) -> dict:
        module = bot_module(create_file_storage=storage_factory(storage))
        with runner(module=module) as r, r.client() as client:
            response = client.post("/start", json=body)
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_webrtc_advertises_the_session_scoped_route(self):
        result = self.start({"transport": "webrtc"}, MagicMock())
        self.assertEqual(result["fileUploadUrl"], f"/sessions/{result['sessionId']}/files")

    def test_webrtc_omits_the_url_when_uploads_are_disabled(self):
        result = self.start({"transport": "webrtc"}, None)
        self.assertNotIn("fileUploadUrl", result)

    def test_websocket_advertises_the_flat_route(self):
        # The websocket /start sessionId is never registered (the bot mints
        # its own at connect time), so the session-scoped route would 404.
        result = self.start({"transport": "websocket"}, MagicMock())
        self.assertEqual(result["fileUploadUrl"], "/files")

    def test_telephony_advertises_nothing(self):
        result = self.start({"transport": "twilio"}, MagicMock())
        self.assertNotIn("fileUploadUrl", result)


class TestStatusTransports(unittest.TestCase):
    """GET /status reports only the transports /start would accept."""

    def status_transports(self, *argv: str, enabled: Iterable[str] = ROUTE_GROUPS) -> list[str]:
        with runner(*argv, enabled=enabled) as r, r.client() as client:
            response = client.get("/status")
        self.assertEqual(response.status_code, 200)
        return response.json()["transports"]

    def test_status_filters_out_disabled_transports(self):
        self.assertEqual(self.status_transports(enabled={"webrtc", "daily"}), ["webrtc", "daily"])

    def test_status_lists_all_transports_when_enabled(self):
        self.assertEqual(self.status_transports(), ALL_TRANSPORTS)

    def test_status_with_t_reports_only_that_transport(self):
        self.assertEqual(self.status_transports("-t", "daily"), ["daily"])

    def test_status_with_t_reports_nothing_when_its_routes_are_disabled(self):
        self.assertEqual(self.status_transports("-t", "daily", enabled=()), [])


if __name__ == "__main__":
    unittest.main()
