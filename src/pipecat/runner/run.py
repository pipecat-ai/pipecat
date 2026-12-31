#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Pipecat development runner.

This development runner executes Pipecat bots and provides the supporting
infrastructure they need - creating Daily rooms and tokens, managing WebRTC
connections, and setting up telephony webhook/WebSocket infrastructure. It
supports multiple transport types with a unified interface.

Install with::

    uv add "pipecat-ai[runner]"

All bots must implement a `bot(runner_args)` async function as the entry point.
The server automatically discovers and executes this function when connections
are established.

By default the runner starts a single FastAPI server that supports WebRTC, Daily,
and telephony transports simultaneously. Clients declare which transport they want
via the ``transport`` field in the ``/start`` request body (default: ``"webrtc"``).

Single transport example::

    async def bot(runner_args: RunnerArguments):
        transport = DailyTransport(
            runner_args.room_url,
            runner_args.token,
            "Bot",
            DailyParams(...)
        )
        # Your bot logic here
        await run_pipeline(transport)

    if __name__ == "__main__":
        from pipecat.runner.run import main
        main()

Multiple transport example::

    async def bot(runner_args: RunnerArguments):
        # Type-safe transport detection
        if isinstance(runner_args, DailyRunnerArguments):
            transport = setup_daily_transport(runner_args)  # Your application code
        elif isinstance(runner_args, SmallWebRTCRunnerArguments):
            transport = setup_webrtc_transport(runner_args)  # Your application code
        elif isinstance(runner_args, WebSocketRunnerArguments):
            transport = setup_telephony_transport(runner_args)  # Your application code

        # Your bot implementation
        await run_pipeline(transport)

Supported transports:

- Daily - Creates rooms and tokens, runs bot as participant
- LiveKit - Mints room tokens, runs bot as participant
- MOQ - Media over QUIC, connects to a MOQ relay for pub/sub streaming
- Telephony - Handles webhook and WebSocket connections for Twilio, Telnyx, Plivo, Exotel,
  and Amazon Connect (WebSocket only; set AMAZON_CONNECT_A2A_API_KEY)
- WebRTC - Provides local WebRTC interface with prebuilt UI

The ``/start`` endpoint accepts::

    {
        "transport": "webrtc",        // "webrtc" | "daily" | "livekit" | "twilio" |
                                      // "telnyx" | "plivo" | "exotel" | "sip" — default: "webrtc"

        // WebRTC-specific
        "enableDefaultIceServers": false,
        "body": {...},

        // Daily-specific
        "createDailyRoom": true,
        "dailyRoomProperties": {...},
        "dailyMeetingTokenProperties": {...},
        "body": {...}
    }

To run locally:

- All transports (default): ``python bot.py``
- Daily only: ``python bot.py -t daily``
- Daily (direct, testing only): ``python bot.py -d``
- ESP32: ``python bot.py -t webrtc --esp32 --host 192.168.1.100``
- WebRTC with custom STUN/TURN: ``python bot.py -t webrtc --ice-servers
  stun:stun.l.google.com:19302 '{"urls": "turn:turn.example.com:3478", "username":
  "user", "credential": "pass"}'`` (or set ``PIPECAT_ICE_SERVERS``)
- Exotel: ``python bot.py -t exotel`` (no proxy needed, but ngrok connection to HTTP 7860 is required)
- LiveKit only: ``python bot.py -t livekit``
- MOQ (bot is the server, local dev): ``python bot.py -t moq`` (serve mode and
  ``--moq-tls-generate localhost`` are the defaults)
- MOQ (bot and browser both dial a relay): ``python bot.py -t moq --moq-connect
  https://cdn.moq.dev/anon``
- Phone, with the Pipecat Prebuilt app: ``python bot.py --host 0.0.0.0``, then scan the
  QR code the runner prints
- SIP (server: ``/start`` with transport ``sip`` and the Daily SIP-trunk webhook at
  ``/daily-sip-trunk-webhook``): ``python bot.py -t sip``
- SIP (direct, one bot registers at once, no server): ``python bot.py -t sip -d``
- Telephony: ``python bot.py -t twilio -x your_username.ngrok.io``
- WebRTC only: ``python bot.py -t webrtc``
- WhatsApp: ``python bot.py --whatsapp``
"""

import argparse
import asyncio
import base64
import codecs
import hashlib
import hmac
import importlib.util
import io
import json
import mimetypes
import os
import secrets
import socket
import sys
import time
import unicodedata
import uuid
from contextlib import asynccontextmanager
from http import HTTPMethod
from pathlib import Path
from typing import Any, TypedDict
from urllib.parse import urlencode

import aiohttp
import yaml
from fastapi.responses import FileResponse, Response
from loguru import logger

from pipecat.runner.moq import (
    DEFAULT_MOQ_BOT_ID,
    DEFAULT_MOQ_CLIENT_ID,
    DEFAULT_MOQ_SERVE_BIND,
    _build_moq_client_config,
    _new_session_namespace,
    _validate_moq_args,
)
from pipecat.runner.types import (
    DailyRunnerArguments,
    LiveKitRunnerArguments,
    MOQRunnerArguments,
    RunnerArguments,
    SmallWebRTCRunnerArguments,
    VonageRunnerArguments,
    WebSocketRunnerArguments,
)
from pipecat.runner.vonage import configure as configure_vonage
from pipecat.utils.file_storage import FileStorage, LocalFileStorage
from pipecat.utils.security.allowed_origins import is_origin_allowed

try:
    import uvicorn
    from dotenv import load_dotenv
    from fastapi import (
        BackgroundTasks,
        FastAPI,
        File,
        Header,
        HTTPException,
        Request,
        UploadFile,
        WebSocket,
    )
    from fastapi.encoders import jsonable_encoder
    from fastapi.exceptions import RequestValidationError
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
except ImportError as e:
    logger.error(f"Runner dependencies not available: {e}")
    logger.error('To use Pipecat runners, install with: uv add "pipecat-ai[runner]"')
    raise ImportError(
        'Runner dependencies required. Install with: uv add "pipecat-ai[runner]"'
    ) from e


load_dotenv(override=True)
os.environ["ENV"] = "local"

TELEPHONY_TRANSPORTS = ["twilio", "telnyx", "plivo", "exotel", "amazon_connect"]
TRANSPORT_ROUTE_DEPENDENCIES = {
    "daily": ("daily",),
    "livekit": ("livekit.api",),
    "webrtc": ("aiortc",),
    "telephony": ("fastapi", "websockets"),
    "websocket": ("fastapi", "websockets"),
    "moq": ("moq", "cryptography"),
    "sip": ("baresip",),
}
TRANSPORT_INSTALL_HINTS = {
    "daily": "install pipecat-ai[daily]",
    "livekit": "install pipecat-ai[livekit]",
    "webrtc": "install pipecat-ai[webrtc]",
    "telephony": "install pipecat-ai[websocket]",
    "websocket": "install pipecat-ai[websocket]",
    "moq": "install pipecat-ai[moq]",
    "sip": "install pipecat-ai[sip]",
}

# Mirror Pipecat Cloud's 4-hour max session limit so dev rooms get cleaned up.
PIPECAT_ROOM_EXP_HOURS = 4.0

RUNNER_DOWNLOADS_FOLDER: str | None = None
RUNNER_FILE_STORAGE: FileStorage | None = None
RUNNER_HOST: str = "localhost"
RUNNER_PORT: int = 7860

# Per-process HMAC secret for WebSocket token authentication. Auto-generated so
# tokens from one runner instance cannot be replayed against another.
_WS_AUTH_SECRET: bytes = secrets.token_bytes(32)

app: FastAPI = FastAPI()
"""The FastAPI application instance.

Import this to add custom routes from other packages before calling
:func:`main`::

    from pipecat.runner.run import app, main

    @app.get("/my-route")
    async def my_route():
        return {"hello": "world"}

    if __name__ == "__main__":
        main()
"""

# Bot sessions started from a request handler outlive the response, and the event
# loop only holds a weak reference to a task, so one that nothing else references
# can be collected while it is still running.
_bot_sessions: set[asyncio.Task] = set()


def _start_bot_session(coro) -> asyncio.Task:
    """Run a bot in the background, holding a reference until it finishes."""
    task = asyncio.create_task(coro)
    _bot_sessions.add(task)
    task.add_done_callback(_bot_sessions.discard)
    return task


# Upload URLs saved through the session-scoped upload route, per session, so a
# session's files can be removed when it ends.
_SESSION_UPLOAD_URLS: dict[str, list[str]] = {}


async def _delete_session_uploads(session_id: str):
    """Best-effort deletion of the files uploaded through a session's upload route."""
    file_urls = _SESSION_UPLOAD_URLS.pop(session_id, None)
    if not file_urls or RUNNER_FILE_STORAGE is None:
        return
    for file_url in file_urls:
        try:
            await RUNNER_FILE_STORAGE.delete(file_url)
        except Exception as e:
            logger.warning(f"Failed to delete session upload {file_url}: {e}")


async def _run_bot_session(coro, session_id: str, active_sessions: dict[str, Any] | None):
    """Run a bot session, releasing its session resources when it ends.

    Removes the session from `active_sessions` — closing the
    ``/sessions/{session_id}/...`` routes for it — and deletes any files
    uploaded through the session's upload route.
    """
    try:
        await coro
    finally:
        if active_sessions is not None:
            active_sessions.pop(session_id, None)
        await _delete_session_uploads(session_id)


def _is_module_available(module: str) -> bool:
    """Check whether a module can be imported without importing it.

    Args:
        module: Fully-qualified module name to check.

    Returns:
        ``True`` if Python can resolve the module, ``False`` otherwise.
    """
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _transport_route_dependencies(transport: str) -> tuple[str, ...]:
    """Return module dependencies required for a transport route.

    Args:
        transport: Transport name from the runner request or CLI.

    Returns:
        Module names required to enable the transport route.
    """
    if transport in TELEPHONY_TRANSPORTS:
        return TRANSPORT_ROUTE_DEPENDENCIES["telephony"]
    return TRANSPORT_ROUTE_DEPENDENCIES.get(transport, ())


def _transport_routes_enabled(transport: str) -> bool:
    """Return whether a transport route can run in this environment.

    Args:
        transport: Transport name from the runner request or CLI.

    Returns:
        ``True`` if the requested transport is enabled.
    """
    return all(_is_module_available(module) for module in _transport_route_dependencies(transport))


def _runner_url(args: argparse.Namespace) -> str:
    """Return the browser URL for the runner prebuilt client."""
    return f"http://{args.host}:{args.port}"


def _lan_address(host: str) -> str | None:
    """Return the address a phone on the same network reaches the runner at.

    Args:
        host: The address the runner listens on.

    Returns:
        ``host`` itself for a specific address, this machine's LAN address
        when listening on all interfaces, or ``None`` for a loopback address
        or when no LAN address is found.
    """
    if host == "localhost" or host == "::1" or host.startswith("127."):
        return None
    if host not in ("0.0.0.0", "::"):
        return host
    # Connecting a UDP socket sends nothing; it only picks the outgoing interface.
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            address = s.getsockname()[0]
    except OSError:
        return None
    return None if address.startswith("127.") else address


def _mobile_link(args: argparse.Namespace) -> str | None:
    """Return the link that opens Pipecat Prebuilt, the mobile app, on this bot.

    Args:
        args: Parsed runner arguments.

    Returns:
        A ``pipecat://connect`` link, or ``None`` when a phone can't reach the
        runner. The link names no transport: the app asks ``/status`` which
        ones the runner supports.
    """
    address = _lan_address(args.host)
    if address is None:
        return None
    if ":" in address:
        address = f"[{address}]"
    query = {"url": f"http://{address}:{args.port}"}
    return f"pipecat://connect?{urlencode(query, safe=':/')}"


def _print_mobile_qr(args: argparse.Namespace):
    """Print the mobile link, and a QR code of it for the phone's camera."""
    link = _mobile_link(args)
    if link is None:
        return
    print(f"   → Mobile: {link}")
    try:
        import segno
    except ModuleNotFoundError:
        return
    print()
    segno.make(link).terminal(out=sys.stdout, compact=True, border=2)


def _transport_status_lists() -> tuple[list[str], list[str]]:
    """Return enabled and disabled transport labels for the startup banner."""
    transports = ["daily", "livekit", "webrtc", "telephony", "websocket", "moq", "sip"]
    enabled = []
    disabled = []

    for label in transports:
        if _transport_routes_enabled(label):
            enabled.append(label)
        else:
            disabled.append(f"{label} ({TRANSPORT_INSTALL_HINTS[label]})")

    return enabled, disabled


def _format_transport_status(labels: list[str]) -> str:
    """Format a startup banner transport status list."""
    return ", ".join(labels) if labels else "none"


def _generate_ws_token(ttl: int = 300) -> str:
    """Return a signed, self-expiring WebSocket session token.

    The token is ``<base64url-payload>.<hmac-sha256-hex>`` where the payload
    encodes ``{"exp": unix_timestamp, "jti": random_nonce}``. Valid for ``ttl``
    seconds (default 5 min). The nonce ensures uniqueness within the same second.
    """
    payload = (
        base64.urlsafe_b64encode(
            json.dumps({"exp": int(time.time()) + ttl, "jti": secrets.token_hex(8)}).encode()
        )
        .decode()
        .rstrip("=")
    )
    sig = hmac.new(_WS_AUTH_SECRET, payload.encode(), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def _verify_and_consume_ws_token(used: set[str], token: str) -> bool:
    """Validate a WebSocket session token and mark it as used (one-time use).

    Args:
        used: Set of already-consumed tokens (mutated on success).
        token: Token string obtained from :func:`_generate_ws_token`.

    Returns:
        ``True`` if the token has a valid signature, has not expired, and has
        not been used before. Adds the token to ``used`` on success so replay
        attempts are rejected.
    """
    try:
        payload, sig = token.rsplit(".", 1)
    except ValueError:
        return False
    expected = hmac.new(_WS_AUTH_SECRET, payload.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, sig):
        return False
    padded = payload + "=" * (-len(payload) % 4)
    try:
        data = json.loads(base64.urlsafe_b64decode(padded))
    except Exception:
        return False
    if time.time() > data.get("exp", 0):
        return False
    if token in used:
        return False
    used.add(token)
    return True


def _extract_ws_token(websocket) -> str | None:
    """Extract a WebSocket session token from the connection handshake.

    Checks, in order:

    1. ``Authorization: Bearer <token>`` request header.
    2. ``?token=<token>`` query parameter.

    Returns the token string, or ``None`` if not present.
    """
    auth = websocket.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return websocket.query_params.get("token")


def _print_security_status(args: argparse.Namespace):
    """Print security status lines (auth + origin restriction)."""
    if args.ws_auth == "token":
        print("   → WebSocket auth:  token (HMAC, call /start to obtain a token)")
    if args.allowed_origins:
        print(f"   → Allowed origins: {', '.join(args.allowed_origins)}")
    else:
        print("   → Allowed origins: all (no restriction)")


def _style_banner_line(text: str) -> str:
    """Apply the development-runner banner's style (dim cyan) to one line.

    Returns the text unchanged when stdout is not a TTY (e.g. redirected or
    captured) or ``NO_COLOR`` is set, so escape codes never leak into logs.
    """
    if sys.stdout.isatty() and not os.environ.get("NO_COLOR"):
        return f"\033[2;36m{text}\033[0m"  # dim + cyan
    return text


def _display_width(text: str) -> int:
    """Return the number of terminal columns ``text`` occupies.

    Counts East-Asian wide/fullwidth characters (including emoji) as two
    columns, and combining marks and variation selectors as zero, so bordered
    lines align regardless of how a terminal sizes wide glyphs.
    """
    width = 0
    for ch in text:
        # Combining marks and variation selectors (VS1-VS16) add no width.
        if unicodedata.combining(ch) or 0xFE00 <= ord(ch) <= 0xFE0F:
            continue
        width += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return width


def _ensure_utf8_output():
    """Switch stdout and stderr to UTF-8 if they use another encoding.

    The runner prints box drawing characters and emoji. On Windows, a stream
    redirected to a file or pipe uses the ANSI code page (e.g. cp1252), which
    can't encode them, so printing would raise ``UnicodeEncodeError``. Both
    streams switch so that output redirected to one file shares one encoding.
    """
    for stream in (sys.stdout, sys.stderr):
        if not isinstance(stream, io.TextIOWrapper):
            continue
        if codecs.lookup(stream.encoding).name != "utf-8":
            stream.reconfigure(encoding="utf-8", errors=stream.errors)


def _print_dev_runner_banner():
    """Print a bordered banner identifying this as the development runner.

    Names the runner and links to the deployment docs. Rendered dim so it
    doesn't compete with the connection details that follow.
    """
    lines = [
        "ᓚᘏᗢ PIPECAT DEVELOPMENT RUNNER",
        "",
        "Learn about running bots locally and in production:",
        "https://docs.pipecat.ai/pipecat/deployment/overview",
    ]
    width = max(_display_width(line) for line in lines)
    print()
    print(_style_banner_line("╭" + "─" * (width + 2) + "╮"))
    for line in lines:
        padding = " " * (width - _display_width(line))
        print(_style_banner_line(f"│ {line}{padding} │"))
    print(_style_banner_line("╰" + "─" * (width + 2) + "╯"))


def _print_startup_message(args: argparse.Namespace):
    """Print connection information for the development runner."""
    print()
    if args.transport is None:
        enabled, disabled = _transport_status_lists()
        print("🚀 Bot ready!")
        print(f"   → Open: {_runner_url(args)}")
        print(f"   → Enabled transports: {_format_transport_status(enabled)}")
        if disabled:
            print(f"   → Disabled transports: {_format_transport_status(disabled)}")
        _print_security_status(args)
        if "webrtc" in enabled or "daily" in enabled:
            _print_mobile_qr(args)
    elif args.transport == "webrtc":
        if args.esp32:
            print("🚀 Bot ready! (ESP32 mode)")
        elif args.whatsapp:
            print("🚀 Bot ready! (WhatsApp)")
        else:
            print("🚀 Bot ready! (WebRTC)")
        if _transport_routes_enabled("webrtc"):
            print(f"   → Open: {_runner_url(args)}")
            if not args.esp32 and not args.whatsapp:
                _print_mobile_qr(args)
        else:
            print(f"   → WebRTC disabled ({TRANSPORT_INSTALL_HINTS['webrtc']})")
    elif args.transport == "daily":
        print("🚀 Bot ready! (Daily)")
        if not _transport_routes_enabled("daily"):
            print(f"   → Daily disabled ({TRANSPORT_INSTALL_HINTS['daily']})")
        else:
            print(f"   → Open: {_runner_url(args)}")
            if args.dialin:
                print(
                    f"   → Daily dial-in webhook: "
                    f"http://{args.host}:{args.port}/daily-dialin-webhook"
                )
                print("   → Configure this URL in your Daily phone number settings")
            _print_mobile_qr(args)
    elif args.transport == "sip":
        print("🚀 Bot ready! (SIP)")
        if not _transport_routes_enabled("sip"):
            print(f"   → SIP disabled ({TRANSPORT_INSTALL_HINTS['sip']})")
        else:
            print(f"   → Start a session: POST http://{args.host}:{args.port}/start")
            print(
                f"   → Daily SIP-trunk webhook: "
                f"http://{args.host}:{args.port}/daily-sip-trunk-webhook"
            )
            print("   → Point the trunk's notification webhook_url at it (through a tunnel)")
    elif args.transport == "livekit":
        print("🚀 Bot ready! (LiveKit)")
        if not _transport_routes_enabled("livekit"):
            print(f"   → LiveKit disabled ({TRANSPORT_INSTALL_HINTS['livekit']})")
        else:
            print(f"   → Open: {_runner_url(args)}")
    elif args.transport in TELEPHONY_TRANSPORTS:
        print(f"🚀 Bot ready! ({args.transport.replace('_', ' ').title()})")
        if not _transport_routes_enabled(args.transport):
            print(f"   → Telephony disabled ({TRANSPORT_INSTALL_HINTS['telephony']})")
        else:
            print(f"   → Open: {_runner_url(args)}")
            if args.proxy:
                print(f"   → XML webhook: http://{args.host}:{args.port}/")
            print(f"   → WebSocket:   ws://{args.host}:{args.port}/ws")
            _print_security_status(args)
    elif args.transport == "websocket":
        print("🚀 Bot ready! (WebSocket)")
        if not _transport_routes_enabled("websocket"):
            print(f"   → WebSocket disabled ({TRANSPORT_INSTALL_HINTS['websocket']})")
        else:
            print(f"   → Open: {_runner_url(args)}")
            scheme = "wss" if args.host != "localhost" else "ws"
            print(f"   → WebSocket:   {scheme}://{args.host}:{args.port}/ws-client")
            _print_security_status(args)
    elif args.transport == "vonage":
        print()
        print("🚀 Bot ready!")
    elif args.transport == "moq":
        print("🚀 Bot ready! (MoQ)")
        if not _transport_routes_enabled("moq"):
            print(f"   → MoQ disabled ({TRANSPORT_INSTALL_HINTS['moq']})")
        else:
            print(f"   → Open: {_runner_url(args)}")
            if args.moq_serve:
                print(f"   → MoQ server: bot serving on {args.moq_bind} (no separate relay needed)")
            else:
                print(f"   → Relay: {args.moq_host}:{args.moq_port}{args.moq_path}")
            print(f"   → Namespace: {args.moq_namespace or 'random per session'}")
    print()


def _get_bot_module():
    """Get the bot module from the calling script."""
    import importlib.util

    # Get the main module (the file that was executed)
    main_module = sys.modules["__main__"]

    # Check if it has a bot function
    if hasattr(main_module, "bot"):
        return main_module

    # Try to import 'bot' module from current directory
    try:
        import bot  # type: ignore[import-untyped]

        return bot
    except ImportError:
        pass

    # Look for any .py file in current directory that has a bot function
    # (excluding server.py).
    cwd = os.getcwd()
    for filename in os.listdir(cwd):
        if filename.endswith(".py") and filename != "server.py":
            try:
                module_name = filename[:-3]  # Remove .py extension
                spec = importlib.util.spec_from_file_location(
                    module_name, os.path.join(cwd, filename)
                )
                if spec is None or spec.loader is None:
                    continue
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)

                if hasattr(module, "bot"):
                    return module
            except Exception:
                continue

    raise ImportError(
        "Could not find 'bot' function. Make sure your bot file has a 'bot' function."
    )


def _runner_body(args: argparse.Namespace) -> Any:
    """The ``--runner-body`` file's contents, or ``None`` when none was given.

    A WebSocket session has no ``/start`` request to carry a body, so a bot that
    needs session data (e.g. a vision bot's image path, under an eval) reads it
    from this file instead.
    """
    if not args.runner_body:
        return None
    return yaml.safe_load(Path(args.runner_body).read_text(encoding="utf-8"))


async def _run_telephony_bot(websocket: WebSocket, args: argparse.Namespace):
    """Run a bot for telephony transports, or for an eval harness."""
    bot_module = _get_bot_module()

    # Just pass the WebSocket - let the bot handle parsing
    runner_args = WebSocketRunnerArguments(
        websocket=websocket,
        session_id=str(uuid.uuid4()),
        body=_runner_body(args),
        file_storage=RUNNER_FILE_STORAGE,
    )
    runner_args.cli_args = args

    await bot_module.bot(runner_args)


async def _run_websocket_bot(websocket: WebSocket, args: argparse.Namespace):
    """Run a bot for plain WebSocket transport."""
    bot_module = _get_bot_module()

    runner_args = WebSocketRunnerArguments(
        file_storage=RUNNER_FILE_STORAGE,
        websocket=websocket,
        transport_type="websocket",
        session_id=str(uuid.uuid4()),
        body=_runner_body(args),
    )
    runner_args.cli_args = args

    await bot_module.bot(runner_args)


def _setup_websocket_routes(app: FastAPI, args: argparse.Namespace, ws_used_tokens: set[str]):
    """Set up the plain WebSocket route at ``/ws-client``.

    When ``args.ws_auth == "token"``, connections must present a valid HMAC
    session token obtained via ``POST /start``. The token may be supplied as:

    - ``Authorization: Bearer <token>`` header
    - ``?token=<token>`` query parameter
    - URL path segment: ``/ws-client/<token>``

    Invalid or missing tokens are rejected with WebSocket close code 4003.
    """
    if not _transport_routes_enabled("websocket"):
        return

    async def _handle_plain_ws(websocket: WebSocket, path_token: str | None = None):
        if args.ws_auth == "token":
            token = path_token or _extract_ws_token(websocket)
            if not token or not _verify_and_consume_ws_token(ws_used_tokens, token):
                logger.warning("WebSocket connection rejected: invalid or missing token")
                await websocket.close(code=4003)
                return
        origin = websocket.headers.get("origin", "")
        if not is_origin_allowed(origin, args.allowed_origins):
            logger.warning(f"WebSocket connection rejected: origin '{origin}' not allowed")
            await websocket.close(code=4003)
            return
        await websocket.accept()
        logger.debug("Plain WebSocket connection accepted")
        await _run_websocket_bot(websocket, args)

    @app.websocket("/ws-client")
    async def websocket_client_endpoint(websocket: WebSocket):
        """Handle plain WebSocket connections (non-telephony)."""
        await _handle_plain_ws(websocket)

    @app.websocket("/ws-client/{token}")
    async def websocket_client_endpoint_with_token(websocket: WebSocket, token: str):
        """Handle plain WebSocket connections with token in the URL path."""
        await _handle_plain_ws(websocket, path_token=token)


def _configure_server_app(args: argparse.Namespace):
    """Configure the module-level FastAPI app with routes for all transports."""
    app.add_middleware(
        CORSMiddleware,
        allow_origins=args.allowed_origins or ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # FastAPI returns 422 Unprocessable Entity for Pydantic validation failures by default, but
    # swallows the raw request body in the error response. This handler overrides that behavior to
    # log both the validation errors and the raw body, making it much easier to debug malformed
    # payloads from any transport (WhatsApp, WebRTC, telephony, etc.).
    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        body = await request.body()
        logger.error(f"422 Validation error on {request.url.path}: {exc.errors()}")
        logger.error(
            "Raw body: %s",
            body.decode(errors="replace")[:5000],
        )
        return JSONResponse(status_code=422, content=jsonable_encoder({"detail": exc.errors()}))

    # Shared session store: session_id -> body data. Used by the WebRTC /start
    # flow and the /sessions/{session_id}/... proxy routes.
    active_sessions: dict[str, dict[str, Any]] = {}

    # Consumed WebSocket tokens (one-time use). Shared across both WebSocket
    # endpoint families (/ws and /ws-client).
    ws_used_tokens: set[str] = set()

    _setup_frontend_routes(app)
    # Registered before the WebRTC routes so POST /sessions/{session_id}/files
    # wins over the catch-all /sessions/{session_id}/{path:path} proxy (routes
    # match in registration order).
    _setup_file_uploads_routes(app, active_sessions)
    _setup_webrtc_routes(app, args, active_sessions)
    _setup_daily_routes(app, args)
    _setup_sip_routes(app, args)
    _setup_telephony_routes(app, args, ws_used_tokens)
    _setup_websocket_routes(app, args, ws_used_tokens)
    _setup_unified_start_route(app, args, active_sessions)

    if args.whatsapp:
        _setup_whatsapp_routes(app, args)


def _advertised_file_upload_url(session_id: str | None = None) -> str | None:
    """Determine the uploads route a /start response should advertise.

    The uploads route a /start response should advertise, or None when
    uploads are disabled. Returned as a path relative to the /start endpoint
    so clients resolve it against whatever public origin they reached the
    runner on — the runner can't know its public hostname behind a proxy.
    """
    if RUNNER_FILE_STORAGE is None:
        return None
    return f"/sessions/{session_id}/files" if session_id else "/files"


def _setup_unified_start_route(
    app: FastAPI, args: argparse.Namespace, active_sessions: dict[str, dict[str, Any]]
):
    """Register the unified POST /start and GET /status endpoints.

    Handles WebRTC, Daily, and telephony transport start flows. Clients specify
    which transport they want via the ``transport`` field in the request body.
    When ``-t`` was passed on the command line, requests for any other transport
    are rejected with HTTP 400.
    """
    ALL_TRANSPORTS = [
        "webrtc",
        "daily",
        "livekit",
        *TELEPHONY_TRANSPORTS,
        "websocket",
        "moq",
        "sip",
    ]

    @app.get("/status")
    async def status():
        """Return the transports supported by this runner instance."""
        transports = [args.transport] if args.transport is not None else ALL_TRANSPORTS
        transports = [t for t in transports if _transport_routes_enabled(t)]
        return {"status": "ready", "transports": transports}

    class IceServer(TypedDict, total=False):
        urls: str | list[str]
        username: str
        credential: str

    class IceConfig(TypedDict):
        iceServers: list[IceServer]

    class StartBotResult(TypedDict, total=False):
        sessionId: str
        # Where to POST file uploads for this session, when uploads are
        # enabled. A path relative to the /start endpoint's origin (or an
        # absolute URL from backends that know theirs). Omitted when uploads
        # are disabled.
        fileUploadUrl: str
        iceConfig: IceConfig | None
        dailyRoom: str | None
        dailyToken: str | None
        url: str | None
        wsUrl: str | None
        token: str | None
        # MoQ-specific. Carries everything the browser needs to construct
        # an `@pipecat-ai/moq-transport` instance.
        moq: dict[str, Any] | None

    @app.post("/start")
    async def start_agent(request: Request):
        """Start a bot session.

        Accepts::

            {
                "transport": "webrtc",        // "webrtc" | "daily" | "livekit" | "twilio" |
                                              // "telnyx" | "plivo" | "exotel" | "sip" — default: "webrtc"

                // WebRTC-specific
                "enableDefaultIceServers": false,
                "body": {...},

                // Daily-specific
                "createDailyRoom": true,
                "dailyRoomProperties": {...},
                "dailyMeetingTokenProperties": {...},
                "body": {...}
            }

        For WebRTC, ``iceConfig`` in the response carries the servers the runner
        was started with (``--ice-servers`` or ``PIPECAT_ICE_SERVERS``). When the
        runner has none, ``enableDefaultIceServers`` returns a public STUN server
        instead.

        When file uploads are enabled (``-u/--uploads-folder`` or a custom
        storage backend), ``fileUploadUrl`` in the response carries the route
        to POST uploads to, relative to this endpoint's origin — the
        session-scoped route for flows that register their session, the flat
        ``/files`` route otherwise. Omitted when uploads are disabled.

        For SIP, the account comes from ``body.sip_client`` (what a Daily SIP
        trunk sends per call), else the environment, else a provisioned Daily
        SIP client; see :mod:`pipecat.runner.sip`. The bot registers at once.
        """
        try:
            request_data = await request.json()
            logger.debug(f"Received request: {request_data}")
        except Exception as e:
            logger.error(f"Failed to parse request body: {e}")
            request_data = {}

        # Determine transport: explicit field → legacy Daily hint → CLI default → webrtc
        transport = request_data.get("transport")
        if transport is None and request_data.get("createDailyRoom", False):
            transport = "daily"
        if transport is None:
            transport = args.transport or "webrtc"

        # Enforce restriction when -t was explicitly set on the command line
        if args.transport is not None and transport != args.transport:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Transport '{transport}' is not allowed. "
                    f"Server is configured for '{args.transport}' only (-t {args.transport})."
                ),
            )

        if not _transport_routes_enabled(transport):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Transport '{transport}' is disabled in this runner environment. "
                    "Check the startup banner for enabled transports."
                ),
            )

        if transport == "webrtc":
            # WebRTC: register the session; the bot starts when the WebRTC offer arrives.
            session_id = str(uuid.uuid4())
            active_sessions[session_id] = request_data.get("body", {})

            result = StartBotResult(
                sessionId=session_id,
            )
            if upload_url := _advertised_file_upload_url(session_id):
                result["fileUploadUrl"] = upload_url
            # Servers configured on the runner are handed to the client too, so
            # both peers negotiate against the same STUN and TURN servers. They
            # take precedence over the Google STUN fallback.
            if args.ice_servers:
                result["iceConfig"] = IceConfig(
                    iceServers=[IceServer(**server) for server in args.ice_servers]
                )
            elif request_data.get("enableDefaultIceServers"):
                result["iceConfig"] = IceConfig(
                    iceServers=[IceServer(urls=["stun:stun.l.google.com:19302"])]
                )
            return result

        elif transport == "daily":
            create_daily_room = request_data.get("createDailyRoom", False)
            body = request_data.get("body", {})
            daily_room_properties_dict = request_data.get("dailyRoomProperties", None)
            daily_token_properties_dict = request_data.get("dailyMeetingTokenProperties", None)

            bot_module = _get_bot_module()

            existing_room_url = os.getenv("DAILY_ROOM_URL")
            session_id = str(uuid.uuid4())
            result = StartBotResult(sessionId=session_id)

            if create_daily_room or existing_room_url:
                from pipecat.runner.daily import configure
                from pipecat.transports.daily.utils import (
                    DailyMeetingTokenProperties,
                    DailyRoomProperties,
                )

                async with aiohttp.ClientSession() as session:
                    room_properties = None
                    if daily_room_properties_dict:
                        daily_room_properties_dict.setdefault(
                            "exp", time.time() + PIPECAT_ROOM_EXP_HOURS * 3600
                        )
                        daily_room_properties_dict.setdefault("eject_at_room_exp", True)
                        try:
                            room_properties = DailyRoomProperties(**daily_room_properties_dict)
                            logger.debug(f"Using custom room properties: {room_properties}")
                        except Exception as e:
                            logger.error(f"Failed to parse dailyRoomProperties: {e}")

                    token_properties = None
                    if daily_token_properties_dict:
                        try:
                            token_properties = DailyMeetingTokenProperties(
                                **daily_token_properties_dict
                            )
                            logger.debug(f"Using custom token properties: {token_properties}")
                        except Exception as e:
                            logger.error(f"Failed to parse dailyMeetingTokenProperties: {e}")

                    room_url, token = await configure(
                        session,
                        room_exp_duration=PIPECAT_ROOM_EXP_HOURS,
                        room_properties=room_properties,
                        token_properties=token_properties,
                    )
                    runner_args = DailyRunnerArguments(
                        file_storage=RUNNER_FILE_STORAGE,
                        room_url=room_url,
                        token=token,
                        body=body,
                        session_id=session_id,
                    )
                    result["dailyRoom"] = room_url
                    result["dailyToken"] = token
            else:
                runner_args = RunnerArguments(
                    body=body, session_id=session_id, file_storage=RUNNER_FILE_STORAGE
                )
            if upload_url := _advertised_file_upload_url(session_id):
                result["fileUploadUrl"] = upload_url

            runner_args.cli_args = args

            active_sessions[session_id] = body
            _start_bot_session(
                _run_bot_session(bot_module.bot(runner_args), session_id, active_sessions)
            )
            return result

        elif transport == "livekit":
            from pipecat.runner.livekit import generate_session_tokens, livekit_credentials

            livekit_url, api_key, api_secret = livekit_credentials()

            body = request_data.get("body", {})
            room_name = os.getenv("LIVEKIT_ROOM_NAME") or f"pipecat-{uuid.uuid4().hex[:8]}"
            session_id = str(uuid.uuid4())
            agent_token, user_token = generate_session_tokens(
                room_name, session_id, api_key, api_secret
            )

            bot_module = _get_bot_module()
            runner_args = LiveKitRunnerArguments(
                file_storage=RUNNER_FILE_STORAGE,
                room_name=room_name,
                url=livekit_url,
                token=agent_token,
                body=body,
                session_id=session_id,
            )
            runner_args.cli_args = args
            active_sessions[session_id] = body
            _start_bot_session(
                _run_bot_session(bot_module.bot(runner_args), session_id, active_sessions)
            )

            result = StartBotResult(
                url=livekit_url,
                token=user_token,
                sessionId=session_id,
            )
            if upload_url := _advertised_file_upload_url(session_id):
                result["fileUploadUrl"] = upload_url
            return result

        elif transport == "sip":
            # SIP: the body is what Pipecat Cloud would pass through to the bot; the account
            # is resolved from it (or the environment, or by provisioning) and the bot
            # registers at once and waits for its call.
            from pipecat.runner.sip import cleanup, configure, sip_runner_arguments

            body = request_data.get("body", {})
            session_id = str(uuid.uuid4())
            async with aiohttp.ClientSession() as session:
                try:
                    config = await configure(session, body=body)
                except Exception as e:
                    raise HTTPException(status_code=400, detail=f"SIP account: {e}")

            async def _delete_provisioned_client():
                if not config.provisioned:
                    return
                async with aiohttp.ClientSession() as cleanup_session:
                    await cleanup(cleanup_session, config)

            base = RunnerArguments(
                body=body, session_id=session_id, file_storage=RUNNER_FILE_STORAGE
            )
            base.cli_args = args
            try:
                runner_args = sip_runner_arguments(config, base)
            except ValueError as e:
                await _delete_provisioned_client()
                raise HTTPException(status_code=500, detail=str(e))

            bot_module = _get_bot_module()
            bot_coro = bot_module.bot(runner_args)

            async def _bot_then_cleanup():
                try:
                    await bot_coro
                    # The signals are uvicorn's, which shuts the server down on them.
                    await _wait_for_sip_call_transfers(handle_signals=False)
                finally:
                    await _delete_provisioned_client()

            _start_bot_session(_bot_then_cleanup())
            return StartBotResult(sessionId=session_id)

        elif transport in TELEPHONY_TRANSPORTS:
            # Telephony: the bot starts when the provider connects to /ws.
            # Return the WebSocket URL so the caller knows where to point their provider.
            scheme = "wss" if args.host != "localhost" else "ws"
            result = StartBotResult(wsUrl=f"{scheme}://{args.host}:{args.port}/ws")
            if args.ws_auth == "token":
                result["token"] = _generate_ws_token()
            return result

        elif transport == "websocket":
            # Plain WebSocket: the bot starts when the client connects to /ws-client.
            scheme = "wss" if args.host != "localhost" else "ws"
            session_id = str(uuid.uuid4())
            token = _generate_ws_token() if args.ws_auth == "token" else None
            result = StartBotResult(
                wsUrl=f"{scheme}://{args.host}:{args.port}/ws-client",
                sessionId=session_id,
                token=token,
            )
            # The flat route: this session_id is never registered — the bot
            # mints its own at connect time — so the session-scoped uploads
            # route would reject it.
            if upload_url := _advertised_file_upload_url(None):
                result["fileUploadUrl"] = upload_url
            return result

        elif transport == "moq":
            # MoQ: spawn the bot and wait for it to finish MoQ bring-up
            # before returning, so the browser's connection arrives at a
            # server that is ready to accept it.
            # Namespace precedence: the client's explicit request, then
            # --moq-namespace, then a fresh random one. Only client mode
            # reaches the last case (_validate_moq_args pins serve mode
            # to a fixed default), and there it's what isolates this
            # session on the shared relay.
            namespace = (
                request_data.get("namespace") or args.moq_namespace or _new_session_namespace()
            )
            body = request_data.get("body", {})
            session_id = str(uuid.uuid4())
            bot_module = _get_bot_module()

            ready_event = asyncio.Event()
            runner_args = MOQRunnerArguments(
                file_storage=RUNNER_FILE_STORAGE,
                host=args.moq_host,
                port=args.moq_port,
                path=args.moq_path,
                namespace=namespace,
                participant_id=args.moq_bot_id,
                peer_id=args.moq_client_id,
                verify_ssl=not args.moq_tls_insecure,
                serve=args.moq_serve,
                bind=args.moq_bind,
                serve_tls_host=args.moq_tls_host,
                serve_tls_cert=args.moq_tls_cert,
                serve_tls_key=args.moq_tls_key,
                body=body,
                session_id=session_id,
                ready_event=ready_event,
            )
            runner_args.cli_args = args

            active_sessions[session_id] = body
            _start_bot_session(
                _run_bot_session(bot_module.bot(runner_args), session_id, active_sessions)
            )
            try:
                await asyncio.wait_for(ready_event.wait(), timeout=15.0)
            except TimeoutError:
                raise HTTPException(
                    status_code=504,
                    detail="Bot did not become ready within 15s",
                )

            result = StartBotResult(
                sessionId=session_id,
                moq=_build_moq_client_config(args, namespace, runner_args.cert_fingerprints),
            )
            if upload_url := _advertised_file_upload_url(session_id):
                result["fileUploadUrl"] = upload_url
            return result

        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown transport '{transport}'.",
            )


def _resolve_download_path(folder: str, filename: str) -> Path:
    """Resolve a download path and ensure it stays within the downloads folder."""
    allowed_base = Path(folder).resolve()
    file_path = (allowed_base / filename).resolve()

    if not file_path.is_relative_to(allowed_base):
        raise HTTPException(status_code=403, detail="Access denied")

    return file_path


def _setup_frontend_routes(app: FastAPI):
    """Mount the prebuilt frontend UI and root redirect for all transports."""
    try:
        from pipecat_ai_prebuilt.frontend import PipecatPrebuiltUI
    except ImportError as e:
        logger.error(f"Prebuilt frontend not available: {e}")
        return

    app.mount("/client", PipecatPrebuiltUI)

    @app.get("/", include_in_schema=False)
    async def root_redirect():
        """Redirect root requests to client interface."""
        return RedirectResponse(url="/client/")


def _setup_webrtc_routes(
    app: FastAPI, args: argparse.Namespace, active_sessions: dict[str, dict[str, Any]]
):
    """Set up WebRTC-specific routes."""
    if not _transport_routes_enabled("webrtc"):
        return

    try:
        from pipecat.transports.smallwebrtc.connection import IceServer, SmallWebRTCConnection
        from pipecat.transports.smallwebrtc.request_handler import (
            IceCandidate,
            SmallWebRTCPatchRequest,
            SmallWebRTCRequest,
            SmallWebRTCRequestHandler,
        )
    except ImportError as e:
        logger.warning(f"WebRTC routes disabled after dependency check passed: {e}")
        return

    @app.get("/files/{filename:path}")
    async def download_file(filename: str):
        """Handle file downloads."""
        if not args.downloads_folder:
            logger.warning(f"Attempting to download {filename}, but downloads folder not setup.")
            raise HTTPException(404)

        file_path = _resolve_download_path(args.downloads_folder, filename)
        if not file_path.exists():
            raise HTTPException(404)

        media_type, _ = mimetypes.guess_type(file_path)

        return FileResponse(path=file_path, media_type=media_type, filename=file_path.name)

    # Initialize the SmallWebRTC request handler. The configured ICE servers are
    # what the bot's own peer connection uses to gather server-reflexive and
    # relay candidates; without them it only ever offers host candidates.
    ice_servers = [IceServer(**server) for server in args.ice_servers]
    small_webrtc_handler: SmallWebRTCRequestHandler = SmallWebRTCRequestHandler(
        ice_servers=ice_servers or None, esp32_mode=args.esp32, host=args.host
    )

    @app.post("/api/offer")
    async def offer(
        request: SmallWebRTCRequest,
        background_tasks: BackgroundTasks,
        session_id: str | None = None,
    ):
        """Handle WebRTC offer requests via SmallWebRTCRequestHandler."""
        # When called via the /sessions/{session_id}/api/offer proxy the
        # session_id is threaded through; for direct /api/offer calls we mint
        # one so bots see a stable identifier in either path.
        resolved_session_id = session_id or str(uuid.uuid4())

        # Prepare runner arguments with the callback to run your bot
        async def webrtc_connection_callback(connection: SmallWebRTCConnection):
            bot_module = _get_bot_module()

            runner_args = SmallWebRTCRunnerArguments(
                file_storage=RUNNER_FILE_STORAGE,
                webrtc_connection=connection,
                body=request.request_data,
                session_id=resolved_session_id,
            )
            runner_args.cli_args = args
            background_tasks.add_task(
                _run_bot_session, bot_module.bot(runner_args), resolved_session_id, active_sessions
            )

        # Delegate handling to SmallWebRTCRequestHandler
        answer = await small_webrtc_handler.handle_web_request(
            request=request,
            webrtc_connection_callback=webrtc_connection_callback,
        )
        return answer

    @app.patch("/api/offer")
    async def ice_candidate(request: SmallWebRTCPatchRequest):
        """Handle WebRTC new ice candidate requests."""
        logger.debug(f"Received patch request: {request}")
        await small_webrtc_handler.handle_patch_request(request)
        return {"status": "success"}

    @app.api_route(
        "/sessions/{session_id}/{path:path}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    )
    async def proxy_request(
        session_id: str, path: str, request: Request, background_tasks: BackgroundTasks
    ):
        """Mimic Pipecat Cloud's proxy."""
        active_session = active_sessions.get(session_id)
        if active_session is None:
            return Response(content="Invalid or not-yet-ready session_id", status_code=404)

        if path.endswith("api/offer"):
            # Parse the request body and convert to SmallWebRTCRequest
            try:
                request_data = await request.json()
                if request.method == HTTPMethod.POST.value:
                    webrtc_request = SmallWebRTCRequest(
                        sdp=request_data["sdp"],
                        type=request_data["type"],
                        pc_id=request_data.get("pc_id"),
                        restart_pc=request_data.get("restart_pc"),
                        request_data=request_data.get("request_data")
                        or request_data.get("requestData")
                        or active_session,
                    )
                    return await offer(webrtc_request, background_tasks, session_id=session_id)
                elif request.method == HTTPMethod.PATCH.value:
                    patch_request = SmallWebRTCPatchRequest(
                        pc_id=request_data["pc_id"],
                        candidates=[IceCandidate(**c) for c in request_data.get("candidates", [])],
                    )
                    return await ice_candidate(patch_request)
            except Exception as e:
                logger.error(f"Failed to parse WebRTC request: {e}")
                return Response(content="Invalid WebRTC request", status_code=400)

        logger.info(f"Received request for path: {path}")
        return Response(status_code=200)

    @asynccontextmanager
    async def smallwebrtc_lifespan(app: FastAPI):
        """Manage FastAPI application lifecycle and cleanup connections."""
        yield
        await small_webrtc_handler.close()

    # Add the SmallWebRTC lifespan to the app
    _add_lifespan_to_app(app, smallwebrtc_lifespan)


def _add_lifespan_to_app(app: FastAPI, new_lifespan):
    """Add a new lifespan context manager to the app, combining with existing if present.

    Args:
        app: The FastAPI application instance
        new_lifespan: The new lifespan context manager to add
    """
    if hasattr(app.router, "lifespan_context") and app.router.lifespan_context is not None:
        # If there's already a lifespan context, combine them
        existing_lifespan = app.router.lifespan_context

        @asynccontextmanager
        async def combined_lifespan(app: FastAPI):
            async with existing_lifespan(app):
                async with new_lifespan(app):
                    yield

        app.router.lifespan_context = combined_lifespan
    else:
        # No existing lifespan, use the new one
        app.router.lifespan_context = new_lifespan


def _setup_whatsapp_routes(app: FastAPI, args: argparse.Namespace):
    """Set up WhatsApp-specific routes."""
    required_vars = [
        "WHATSAPP_APP_SECRET",
        "WHATSAPP_PHONE_NUMBER_ID",
        "WHATSAPP_TOKEN",
        "WHATSAPP_WEBHOOK_VERIFICATION_TOKEN",
    ]
    missing = [v for v in required_vars if not os.getenv(v)]
    if missing:
        missing_list = "\n    ".join(missing)
        logger.error(
            f"""Missing required environment variables for WhatsApp transport:
    {missing_list}
            """
        )
        return

    WHATSAPP_APP_SECRET = os.environ["WHATSAPP_APP_SECRET"]
    WHATSAPP_PHONE_NUMBER_ID = os.environ["WHATSAPP_PHONE_NUMBER_ID"]
    WHATSAPP_TOKEN = os.environ["WHATSAPP_TOKEN"]
    WHATSAPP_WEBHOOK_VERIFICATION_TOKEN = os.environ["WHATSAPP_WEBHOOK_VERIFICATION_TOKEN"]

    try:
        from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
        from pipecat.transports.whatsapp.api import WhatsAppConnectCall, WhatsAppWebhookRequest
        from pipecat.transports.whatsapp.client import WhatsAppClient
    except ImportError as e:
        logger.error(f"WhatsApp transport dependencies not installed: {e}")
        return

    # Global WhatsApp client instance
    whatsapp_client: WhatsAppClient | None = None

    @app.get(
        "/whatsapp",
        summary="Verify WhatsApp webhook",
        description="Handles WhatsApp webhook verification requests from Meta",
    )
    async def verify_webhook(request: Request):
        """Verify WhatsApp webhook endpoint.

        This endpoint is called by Meta's WhatsApp Business API to verify
        the webhook URL during setup. It validates the verification token
        and returns the challenge parameter if successful.
        """
        if whatsapp_client is None:
            logger.error("WhatsApp client is not initialized")
            raise HTTPException(status_code=503, detail="Service unavailable")

        params = dict(request.query_params)
        logger.debug(f"Webhook verification request received with params: {list(params.keys())}")

        try:
            result = await whatsapp_client.handle_verify_webhook_request(
                params=params, expected_verification_token=WHATSAPP_WEBHOOK_VERIFICATION_TOKEN
            )
            logger.info("Webhook verification successful")
            return result
        except ValueError as e:
            logger.warning(f"Webhook verification failed: {e}")
            raise HTTPException(status_code=403, detail="Verification failed")

    @app.post(
        "/whatsapp",
        summary="Handle WhatsApp webhook events",
        description="Processes incoming WhatsApp messages and call events",
    )
    async def whatsapp_webhook(
        body: WhatsAppWebhookRequest,
        background_tasks: BackgroundTasks,
        request: Request,
        x_hub_signature_256: str = Header(None),
    ):
        """Handle incoming WhatsApp webhook events.

        For call events, establishes WebRTC connections and spawns bot instances
        in the background to handle real-time communication.
        """
        if whatsapp_client is None:
            logger.error("WhatsApp client is not initialized")
            raise HTTPException(status_code=503, detail="Service unavailable")

        # Validate webhook object type
        if body.object != "whatsapp_business_account":
            logger.warning(f"Invalid webhook object type: {body.object}")
            raise HTTPException(status_code=400, detail="Invalid object type")

        logger.debug(f"Processing WhatsApp webhook: {body.model_dump()}")

        async def connection_callback(connection: SmallWebRTCConnection, call: WhatsAppConnectCall):
            """Handle new WebRTC connections from WhatsApp calls.

            Called when a WebRTC connection is established for a WhatsApp call.
            Spawns a bot instance to handle the conversation.

            Args:
                connection: The established WebRTC connection.
                call: The WhatsApp call metadata (caller phone number, call ID,
                    direction, timestamp, etc.), passed as ``runner_args.body``.
            """
            bot_module = _get_bot_module()
            runner_args = SmallWebRTCRunnerArguments(
                file_storage=RUNNER_FILE_STORAGE,
                webrtc_connection=connection,
                session_id=str(uuid.uuid4()),
                body=call,
            )
            runner_args.cli_args = args
            background_tasks.add_task(bot_module.bot, runner_args)

        try:
            # Process the webhook request
            raw_body = await request.body()
            result = await whatsapp_client.handle_webhook_request(
                body, connection_callback, sha256_signature=x_hub_signature_256, raw_body=raw_body
            )
            logger.debug(f"Webhook processed successfully: {result}")
            return {"status": "success", "message": "Webhook processed successfully"}
        except ValueError as ve:
            logger.warning(f"Invalid webhook request format: {ve}")
            raise HTTPException(status_code=400, detail=f"Invalid request: {str(ve)}")
        except Exception as e:
            logger.error(f"Internal error processing webhook: {e}")
            raise HTTPException(status_code=500, detail="Internal server error processing webhook")

    @asynccontextmanager
    async def whatsapp_lifespan(app: FastAPI):
        """Manage WhatsApp client lifecycle and cleanup connections."""
        nonlocal whatsapp_client

        # Initialize WhatsApp client with persistent HTTP session
        async with aiohttp.ClientSession() as session:
            whatsapp_client = WhatsAppClient(
                whatsapp_token=WHATSAPP_TOKEN,
                whatsapp_secret=WHATSAPP_APP_SECRET,
                phone_number_id=WHATSAPP_PHONE_NUMBER_ID,
                session=session,
            )
            logger.info("WhatsApp client initialized successfully")

            try:
                yield  # Run the application
            finally:
                # Cleanup all active calls on shutdown
                logger.info("Cleaning up WhatsApp client resources...")
                if whatsapp_client:
                    await whatsapp_client.terminate_all_calls()
                logger.info("WhatsApp cleanup completed")

    # Add the WhatsApp lifespan to the app
    _add_lifespan_to_app(app, whatsapp_lifespan)


def _setup_daily_routes(app: FastAPI, args: argparse.Namespace):
    """Set up Daily-specific routes."""
    if not _transport_routes_enabled("daily"):
        return

    @app.get("/daily")
    async def create_room_and_start_agent():
        """Launch a Daily bot and redirect to room."""
        logger.debug("Starting bot with Daily transport and redirecting to Daily room")

        from pipecat.runner.daily import configure

        async with aiohttp.ClientSession() as session:
            room_url, token = await configure(session, room_exp_duration=PIPECAT_ROOM_EXP_HOURS)

            # Start the bot in the background with empty body for GET requests
            bot_module = _get_bot_module()
            runner_args = DailyRunnerArguments(
                file_storage=RUNNER_FILE_STORAGE,
                room_url=room_url,
                token=token,
                session_id=str(uuid.uuid4()),
            )
            runner_args.cli_args = args
            _start_bot_session(bot_module.bot(runner_args))
            return RedirectResponse(room_url)

    if args.dialin:

        @app.post("/daily-dialin-webhook")
        async def handle_dialin_webhook(request: Request):
            """Handle incoming Daily PSTN dial-in webhook.

            This endpoint mimics Pipecat Cloud's dial-in webhook handler.
            It receives Daily webhook data, creates a SIP-enabled room, and starts the bot.

            Expected webhook payload::

                {
                    "From": "+15551234567",
                    "To": "+15559876543",
                    "callId": "uuid-call-id",
                    "callDomain": "uuid-call-domain",
                    "sipHeaders": {...}  // optional
                }

            Returns::

                {
                    "dailyRoom": "https://...",
                    "dailyToken": "...",
                    "sessionId": "uuid"
                }
            """
            logger.debug("Received Daily dial-in webhook")

            try:
                data = await request.json()
                logger.debug(f"Webhook data: {data}")
            except Exception as e:
                logger.error(f"Failed to parse webhook data: {e}")
                raise HTTPException(status_code=400, detail="Invalid JSON payload")

            # Handle webhook verification test (sent by Daily when configuring webhook)
            if data.get("test") or data.get("Test"):
                logger.debug("Webhook verification test received")
                return {"status": "OK"}

            # Validate required fields
            if not all(key in data for key in ["From", "To", "callId", "callDomain"]):
                raise HTTPException(
                    status_code=400,
                    detail="Missing required fields: From, To, callId, callDomain",
                )

            from pipecat.runner.daily import configure
            from pipecat.runner.types import DailyDialinRequest, DialinSettings

            # Create Daily room with SIP capabilities
            async with aiohttp.ClientSession() as session:
                try:
                    room_config = await configure(
                        session,
                        sip_caller_phone=data.get("From"),
                        room_exp_duration=PIPECAT_ROOM_EXP_HOURS,
                    )
                except Exception as e:
                    logger.error(f"Failed to create Daily room: {e}")
                    raise HTTPException(
                        status_code=500, detail=f"Failed to create Daily room: {str(e)}"
                    )

            # Get Daily API URL from environment, fallback to production
            daily_api_url = os.getenv("DAILY_API_URL", "https://api.daily.co/v1")

            # Get Daily API key from environment
            daily_api_key = os.getenv("DAILY_API_KEY")
            if not daily_api_key:
                logger.error("DAILY_API_KEY not found in environment")
                raise HTTPException(
                    status_code=500, detail="DAILY_API_KEY not configured on server"
                )

            # Prepare dial-in settings matching Pipecat Cloud structure
            dialin_settings = DialinSettings(
                call_id=data.get("callId"),
                call_domain=data.get("callDomain"),
                To=data.get("To"),
                From=data.get("From"),
                sip_headers=data.get("sipHeaders"),
            )

            # Create request body matching Pipecat Cloud payload
            request_body = DailyDialinRequest(
                dialin_settings=dialin_settings,
                daily_api_key=daily_api_key,
                daily_api_url=daily_api_url,
            )

            # Generate session ID for both the runner args and the response
            session_id = str(uuid.uuid4())

            # Start bot with dial-in context
            bot_module = _get_bot_module()
            runner_args = DailyRunnerArguments(
                file_storage=RUNNER_FILE_STORAGE,
                room_url=room_config.room_url,
                token=room_config.token,
                body=request_body.model_dump(),
                session_id=session_id,
            )
            runner_args.cli_args = args

            _start_bot_session(bot_module.bot(runner_args))

            # Return response matching Pipecat Cloud format
            return {
                "dailyRoom": room_config.room_url,
                "dailyToken": room_config.token,
                "sessionId": session_id,
            }


def _setup_sip_routes(app: FastAPI, args: argparse.Namespace):
    """Set up the Daily SIP-trunk webhook at ``POST /daily-sip-trunk-webhook``.

    A local stand-in for Pipecat Cloud's handler of Daily SIP-trunk
    notifications, the way ``/daily-dialin-webhook`` stands in for the PSTN
    dial-in one. A ``sip_client`` trunk provisions a SIP client for each call
    and POSTs it to the trunk's ``webhook_url``; this route starts the bot on
    that account and answers at once, while the registrar holds the caller
    until the bot's REGISTER lands. Like the dial-in route it does not verify
    the notification's signature; the cloud handler does.

    Expected notification::

        {
            "event": "sip_trunk.incoming",
            "sip_client": {"username": ..., "password": ..., "domain": ..., "transport": ...},
            "call": {"sipCallIdHeader": ..., "From": ..., "To": ..., ...},
            ...
        }

    The create-time ``sip_trunk.test`` probe is acknowledged and starts
    nothing. A notification without a usable ``sip_client`` is refused rather
    than served from the environment: the caller is addressed to the
    per-call credential, so no other account could take the call. The whole
    notification reaches the bot as ``runner_args.body``.
    """
    if not _transport_routes_enabled("sip"):
        return

    @asynccontextmanager
    async def sip_lifespan(app: FastAPI):
        yield
        # Hang up the calls bots transferred before the server exits.
        waits = list(_sip_call_transfer_waits)
        for wait in waits:
            wait.cancel()
        await asyncio.gather(*waits, return_exceptions=True)

    _add_lifespan_to_app(app, sip_lifespan)

    @app.post("/daily-sip-trunk-webhook")
    async def handle_sip_trunk_webhook(request: Request):
        try:
            data = await request.json()
        except Exception as e:
            logger.error(f"Failed to parse SIP-trunk notification: {e}")
            raise HTTPException(status_code=400, detail="Invalid JSON payload")
        if not isinstance(data, dict):
            raise HTTPException(status_code=400, detail="Invalid JSON payload")

        if data.get("event") == "sip_trunk.test":
            logger.debug("SIP-trunk webhook test received")
            return {"status": "OK"}

        sip_client = data.get("sip_client")
        call = data.get("call")
        if not (
            isinstance(sip_client, dict)
            and all(sip_client.get(key) for key in ("username", "password", "domain"))
            and isinstance(call, dict)
            and call.get("sipCallIdHeader")
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    "Missing required fields: sip_client.username, sip_client.password, "
                    "sip_client.domain, call.sipCallIdHeader"
                ),
            )

        session_id = call["sipCallIdHeader"]
        signed = "x-siptrunk-signature" in request.headers
        logger.info(
            f"SIP-trunk call {session_id} from {call.get('From')} to {call.get('To')}"
            f"{' (duplicate)' if call.get('duplicate') else ''}: "
            f"{'signed' if signed else 'unsigned'} notification, "
            f"registrar hint {sip_client.get('preferred_registrar_ip')}"
        )

        from pipecat.runner.sip import configure, sip_runner_arguments

        async with aiohttp.ClientSession() as session:
            config = await configure(session, body=data)
        base = RunnerArguments(body=data, session_id=session_id, file_storage=RUNNER_FILE_STORAGE)
        base.cli_args = args
        try:
            runner_args = sip_runner_arguments(config, base)
        except ValueError as e:
            raise HTTPException(status_code=500, detail=str(e))

        bot_module = _get_bot_module()
        bot_coro = bot_module.bot(runner_args)

        async def _bot_then_wait():
            await bot_coro
            await _wait_for_sip_call_transfers(handle_signals=False)

        _start_bot_session(_bot_then_wait())
        return {"status": "OK", "sessionId": session_id}


def _setup_telephony_routes(app: FastAPI, args: argparse.Namespace, ws_used_tokens: set[str]):
    """Set up telephony-specific routes.

    The WebSocket endpoint (``/ws``) is always registered so providers can
    connect directly; an eval harness connects there too. The XML webhook
    (``POST /``) is only registered when a specific telephony transport is
    chosen via ``-t`` because the XML template is provider-specific and requires
    a proxy hostname (``--proxy``).

    When ``args.ws_auth == "token"``, connections must present a valid HMAC
    session token obtained via ``POST /start``. The token may be supplied as:

    - ``Authorization: Bearer <token>`` header
    - ``?token=<token>`` query parameter
    - URL path segment: ``/ws/<token>`` (recommended for telephony providers)

    Invalid or missing tokens are rejected with WebSocket close code 4003.
    """
    if not _transport_routes_enabled("telephony"):
        return

    if args.transport in TELEPHONY_TRANSPORTS and args.transport != "amazon_connect":
        # XML response templates (Exotel doesn't use XML webhooks)
        XML_TEMPLATES = {
            "twilio": f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Connect>
    <Stream url="wss://{args.proxy}/ws"></Stream>
  </Connect>
</Response>""",
            "telnyx": f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Connect>
    <Stream url="wss://{args.proxy}/ws" bidirectionalMode="rtp"></Stream>
  </Connect>
</Response>""",
            "plivo": f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Stream bidirectional="true" keepCallAlive="true" contentType="audio/x-mulaw;rate=8000">wss://{args.proxy}/ws</Stream>
</Response>""",
        }

        @app.post("/")
        async def start_call():
            """Handle telephony webhook and return XML response."""
            if args.transport == "exotel":
                # Exotel doesn't use POST webhooks - redirect to proper documentation
                logger.debug("POST Exotel endpoint - not used")
                return {
                    "error": "Exotel doesn't use POST webhooks",
                    "websocket_url": f"wss://{args.proxy}/ws",
                    "note": "Configure the WebSocket URL above in your Exotel App Bazaar Voicebot Applet",
                }
            else:
                logger.debug(f"POST {args.transport.upper()} XML")
                xml_content = XML_TEMPLATES.get(args.transport, "<Response></Response>")
                return HTMLResponse(content=xml_content, media_type="application/xml")

    def _is_amazon_connect_request(websocket: WebSocket) -> bool:
        # Connect marks its upgrade request with the A2A extensions header, which lets the
        # runner tell it apart from other providers before the connection is accepted.
        if args.transport == "amazon_connect":
            return True
        return args.transport is None and "a2a-extensions" in websocket.headers

    async def _handle_amazon_connect_ws(websocket: WebSocket):
        """Authenticate with the API key Connect sends as a bearer token, then run the bot."""
        from pipecat.serializers.amazon_connect import EXTENSION_URI

        api_key = os.environ.get("AMAZON_CONNECT_A2A_API_KEY", "")
        bearer = websocket.headers.get("authorization", "")
        if not api_key or not hmac.compare_digest(bearer.encode(), f"Bearer {api_key}".encode()):
            logger.warning(
                "Amazon Connect connection rejected: invalid bearer token"
                if api_key
                else "Amazon Connect connection rejected: AMAZON_CONNECT_A2A_API_KEY is not set"
            )
            # Closing before accepting fails the upgrade with an HTTP 403.
            await websocket.close()
            return
        await websocket.accept(headers=[(b"a2a-extensions", EXTENSION_URI.encode())])
        await _run_telephony_bot(websocket, args)

    async def _handle_telephony_ws(websocket: WebSocket, path_token: str | None = None):
        if _is_amazon_connect_request(websocket):
            await _handle_amazon_connect_ws(websocket)
            return
        if args.ws_auth == "token":
            token = path_token or _extract_ws_token(websocket)
            if not token or not _verify_and_consume_ws_token(ws_used_tokens, token):
                logger.warning("WebSocket connection rejected: invalid or missing token")
                await websocket.close(code=4003)
                return
        origin = websocket.headers.get("origin", "")
        if not is_origin_allowed(origin, args.allowed_origins):
            logger.warning(f"WebSocket connection rejected: origin '{origin}' not allowed")
            await websocket.close(code=4003)
            return
        await websocket.accept()
        logger.debug("WebSocket connection accepted")
        # Admitted without Connect's bearer token, so it cannot become a Connect session.
        websocket.state.pipecat_generic_telephony = True
        await _run_telephony_bot(websocket, args)

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket):
        """Handle WebSocket connections for telephony."""
        await _handle_telephony_ws(websocket)

    @app.websocket("/ws/{token}")
    async def websocket_endpoint_with_token(websocket: WebSocket, token: str):
        """Handle WebSocket connections for telephony with token in the URL path."""
        await _handle_telephony_ws(websocket, path_token=token)


_MAX_UPLOAD_BYTES = 50 * 1024 * 1024


def _setup_file_uploads_routes(app: FastAPI, active_sessions: dict[str, dict[str, Any]]):
    async def handle_upload(file: UploadFile, session_id: str | None) -> dict[str, Any]:
        if RUNNER_FILE_STORAGE is None:
            raise HTTPException(
                503,
                "File upload is disabled: start the runner with -u/--uploads-folder to set the uploads directory.",
            )
        contents = await file.read(_MAX_UPLOAD_BYTES + 1)
        if len(contents) > _MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"File exceeds {_MAX_UPLOAD_BYTES} byte limit")
        try:
            file_url = await RUNNER_FILE_STORAGE.save(file.filename or "", contents)
        except Exception as e:
            # Custom storage backends raise backend-specific errors (e.g.
            # botocore's ClientError), so catch everything: the client gets a
            # clean 500 either way.
            logger.error(f"Failed to save upload: {e}")
            raise HTTPException(500, "Failed to save file") from e
        if session_id is not None:
            _SESSION_UPLOAD_URLS.setdefault(session_id, []).append(file_url)
        # Use original filename only for format/mime in response
        original_name = Path(file.filename or "").name
        media_type, _ = mimetypes.guess_type(original_name, strict=False)
        media_type = media_type or file.content_type or "application/octet-stream"
        # Matches the RTVI File format, so the client can pass it straight
        # back in a send-file message. The URL is whatever the storage backend
        # minted (`pipecat:<id>` for local storage); the bot's LLM service
        # resolves it at completion time via its FileResolver.
        return {
            "name": original_name,
            "source": {"type": "url", "url": file_url},
            "format": media_type,
        }

    @app.post("/sessions/{session_id}/files")
    async def upload_session_file(session_id: str, file: UploadFile = File(...)):  # noqa: B008
        """Handle file uploads scoped to a session, mirroring Pipecat Cloud's routes.

        Files uploaded here are deleted when the session ends. Requires
        --uploads-folder (or a custom storage backend) to be set.
        """
        if session_id not in active_sessions:
            raise HTTPException(404, "Invalid or not-yet-ready session_id")
        return await handle_upload(file, session_id)

    @app.post("/files")
    async def upload_file(file: UploadFile = File(...)):  # noqa: B008
        """Handle file uploads without a session, for transports whose clients never learn one.

        Prefer the session-scoped route: files uploaded here are only removed
        by the storage backend's own retention (e.g. --uploads-folder-max-files
        trimming), not at session end. Requires --uploads-folder (or a custom
        storage backend) to be set.
        """
        return await handle_upload(file, None)


async def _run_daily_direct(args: argparse.Namespace):
    """Run Daily bot with direct connection (no FastAPI server)."""
    try:
        from pipecat.runner.daily import configure
    except ImportError:
        logger.error("Daily transport dependencies not installed.")
        return

    logger.info("Running with direct Daily connection...")

    async with aiohttp.ClientSession() as session:
        room_url, token = await configure(session, room_exp_duration=PIPECAT_ROOM_EXP_HOURS)

        # Direct connections have no request body, so use empty dict
        runner_args = DailyRunnerArguments(
            file_storage=RUNNER_FILE_STORAGE,
            room_url=room_url,
            token=token,
            session_id=str(uuid.uuid4()),
        )
        runner_args.handle_sigint = True
        runner_args.cli_args = args

        # Get the bot module and run it directly
        bot_module = _get_bot_module()

        print(f"📞 Joining Daily room: {room_url}")
        print("   (Direct connection - no web server needed)")
        print()

        await bot_module.bot(runner_args)


# Server mode: the bot sessions waiting for a SIP call they transferred.
# uvicorn exits by raising again the signal that stopped it, and a SIGTERM
# then ends the process before these tasks would be cancelled, so the
# server's shutdown cancels them first (see _setup_sip_routes): each wait
# then hangs its calls up.
_sip_call_transfer_waits: set[asyncio.Task] = set()


async def _wait_for_sip_call_transfers(handle_signals: bool = True):
    """Stay up for a call the bot transferred, which lives in this process.

    Such a call is still on the bot's SIP account after the bot's pipeline
    has ended; see :func:`pipecat.transports.sip.transport.wait_for_call_transfers`.

    Args:
        handle_signals: Whether SIGINT and SIGTERM end the call while this
            waits. False in server mode, where the signals are uvicorn's and
            the server's shutdown ends the call.
    """
    # A bot that never loaded the SIP transport has transferred nothing.
    transport = sys.modules.get("pipecat.transports.sip.transport")
    if transport is None:
        return
    if handle_signals:
        await transport.wait_for_call_transfers()
        return
    task = asyncio.current_task()
    assert task is not None  # A coroutine awaited by a task.
    _sip_call_transfer_waits.add(task)
    try:
        await transport.wait_for_call_transfers(handle_signals=False)
    finally:
        _sip_call_transfer_waits.discard(task)


async def _run_sip(args: argparse.Namespace):
    """Run a bot with the SIP transport immediately (no FastAPI server).

    baresip registers with the SIP server itself, so there is no HTTP
    signaling route. The account comes from ``--runner-body`` (a YAML or JSON
    file whose ``sip_client`` block names it), else the environment, else a
    temporary Daily SIP client provisioned on the Daily domain and deleted
    again when the bot exits. The environment's SIP settings are applied by
    :func:`pipecat.runner.sip.sip_runner_arguments`, which lists them. The
    body file is also what the bot receives as ``runner_args.body`` (e.g. a
    dial-out destination), since this mode has no ``/start`` request.
    """
    logger.info("Running with SIP transport...")

    from pipecat.runner.sip import cleanup, configure, sip_runner_arguments

    body = _runner_body(args)
    if body is None:
        body = {}

    async with aiohttp.ClientSession() as session:
        try:
            config = await configure(session, body=body)
        except Exception as e:
            logger.error(f"SIP transport: {e}")
            raise SystemExit(1)

        base = RunnerArguments(
            body=body, session_id=str(uuid.uuid4()), file_storage=RUNNER_FILE_STORAGE
        )
        base.handle_sigint = True
        base.cli_args = args
        try:
            runner_args = sip_runner_arguments(config, base)
        except ValueError as e:
            logger.error(f"SIP transport: {e}")
            raise SystemExit(1)

        bot_module = _get_bot_module()

        print(f"📞 SIP account: {config.user}@{config.domain}")
        if config.sip_uri:
            print(f"📞 Dial-in URI: {config.sip_uri}")
        print()

        try:
            await bot_module.bot(runner_args)
            await _wait_for_sip_call_transfers()
        finally:
            await cleanup(session, config)


async def _run_vonage():
    """Run Vonage bot (no FastAPI server)."""
    logger.info("Running Vonage transport...")

    application_id, session_id, token = await configure_vonage()
    runner_args = VonageRunnerArguments(
        file_storage=RUNNER_FILE_STORAGE,
        application_id=application_id,
        vonage_session_id=session_id,
        token=token,
    )
    runner_args.handle_sigint = True

    # Get the bot module and run it directly
    bot_module = _get_bot_module()

    print(f"Joining Vonage session: {runner_args.vonage_session_id}")
    print()

    await bot_module.bot(runner_args)


def _validate_and_clean_proxy(proxy: str) -> str:
    """Validate and clean proxy hostname, removing protocol if present."""
    if not proxy:
        return proxy

    original_proxy = proxy

    # Strip common protocols
    if proxy.startswith(("http://", "https://")):
        proxy = proxy.split("://", 1)[1]
        logger.warning(
            f"Removed protocol from proxy URL. Using '{proxy}' instead of '{original_proxy}'. "
            f"The --proxy argument expects only the hostname (e.g., 'mybot.ngrok.io')."
        )

    # Remove trailing slashes
    proxy = proxy.rstrip("/")

    return proxy


_WS_AUTH_MODES = frozenset({"none", "token"})


def _normalize_ws_auth_mode(raw: str | None) -> str:
    """Normalize ``PIPECAT_WEBSOCKET_AUTH`` / ``--ws-auth`` to ``none`` or ``token``.

    argparse ``choices`` only validate values supplied on the command line. The
    environment default is injected as-is, so ``TOKEN``, leading whitespace, or
    an empty assignment (Windows ``set PIPECAT_WEBSOCKET_AUTH=``) would otherwise
    skip token auth while looking configured.
    """
    if raw is None:
        return "none"
    normalized = raw.strip().lower()
    if normalized == "":
        return "none"
    if normalized not in _WS_AUTH_MODES:
        raise ValueError(f"Invalid WebSocket auth mode {raw!r}. Expected 'none' or 'token'.")
    return normalized


def _parse_ice_servers(value: str | list[str] | None) -> list[dict[str, Any]]:
    """Parse ICE server configuration into a list of plain dictionaries.

    Accepts either the raw ``PIPECAT_ICE_SERVERS`` environment value (a string)
    or the tokens collected by ``--ice-servers`` (a list of strings). Each entry
    is either a bare STUN or TURN URL, or a JSON object with ``urls`` and, for
    TURN, ``username`` and ``credential``. A string value is read as a whole JSON
    array when it starts with ``[`` and as a single JSON object when it starts
    with ``{``; anything else is split on commas into bare URLs.

    Dictionaries are returned rather than ``IceServer`` objects so this stays
    usable when the WebRTC extra is not installed, and so the same values can be
    handed to WebRTC clients as JSON.

    Args:
        value: The raw environment value, the parsed CLI tokens, or None.

    Returns:
        ICE servers as dictionaries with ``urls`` and optional credentials.

    Raises:
        ValueError: If an entry is malformed, is missing ``urls``, or carries a
            key other than ``urls``, ``username``, or ``credential``.
    """
    if not value:
        return []

    if isinstance(value, str):
        text = value.strip()
        if text.startswith("["):
            try:
                entries: list[Any] = json.loads(text)
            except json.JSONDecodeError as e:
                raise ValueError(f"could not parse {text!r} as a JSON array: {e}") from e
            if not isinstance(entries, list):
                raise ValueError(f"expected a JSON array of ICE servers, got {text!r}")
        elif text.startswith("{"):
            entries = [text]
        else:
            entries = [item.strip() for item in text.split(",") if item.strip()]
    else:
        entries = list(value)

    allowed_keys = {"urls", "username", "credential"}
    ice_servers: list[dict[str, Any]] = []

    for entry in entries:
        if isinstance(entry, str):
            text = entry.strip()
            if not text:
                continue
            if not text.startswith("{"):
                ice_servers.append({"urls": text})
                continue
            try:
                entry = json.loads(text)
            except json.JSONDecodeError as e:
                raise ValueError(f"could not parse {text!r} as a JSON object: {e}") from e

        if not isinstance(entry, dict):
            raise ValueError(f"expected a URL or a JSON object, got {entry!r}")

        unknown = set(entry) - allowed_keys
        if unknown:
            raise ValueError(
                f"unsupported key(s) {sorted(unknown)} in {entry!r}; "
                f"supported keys are {sorted(allowed_keys)}"
            )
        if not entry.get("urls"):
            raise ValueError(f"missing 'urls' in {entry!r}")

        ice_servers.append({key: entry[key] for key in entry if entry[key] is not None})

    return ice_servers


def runner_downloads_folder() -> str | None:
    """Returns the folder where files are stored for later download."""
    return RUNNER_DOWNLOADS_FOLDER


def _resolve_file_storage(args: argparse.Namespace) -> FileStorage | None:
    """Determine the storage backend for client uploads, or None to disable them.

    A ``create_file_storage() -> FileStorage | None`` function defined in the
    bot module (alongside ``bot()``) takes precedence: any host that runs the
    bot — this runner, or a cloud platform's base image — discovers and calls
    it the same way, so a bot brings its own backend (e.g. a cloud bucket)
    without host-specific wiring. The factory must be synchronous. Without
    one, ``-u/--uploads-folder`` backs uploads with local disk; with neither,
    uploads are disabled.

    Whatever backend wins here serves the upload endpoints and is injected
    into the bot as ``runner_args.file_storage``.
    """
    try:
        bot_module = _get_bot_module()
    except ImportError:
        # No bot module yet: per-session discovery will surface the error
        # with its usual message. Uploads just fall back to the flag.
        bot_module = None
    factory = getattr(bot_module, "create_file_storage", None)
    if factory is not None:
        file_storage = factory()
        if asyncio.iscoroutine(file_storage):
            file_storage.close()
            raise TypeError("create_file_storage() must be synchronous (got a coroutine)")
        return file_storage
    if args.uploads_folder:
        return LocalFileStorage(args.uploads_folder, args.uploads_folder_max_files)
    return None


def runner_host() -> str:
    """Returns the host name of this runner."""
    return RUNNER_HOST


def runner_port() -> int:
    """Returns the port of this runner."""
    return RUNNER_PORT


def main(parser: argparse.ArgumentParser | None = None):
    """Start the Pipecat development runner.

    Parses command-line arguments and starts a FastAPI server that supports
    WebRTC, Daily, and telephony transports simultaneously. Clients declare
    which transport to use via the ``transport`` field in the ``/start`` body.

    When ``-t`` is provided, the server restricts ``/start`` to that transport
    only and displays transport-specific startup information.

    The runner discovers and runs any ``bot(runner_args)`` function found in the
    calling module.

    Command-line arguments:
       - --host: Server host address (default: localhost)
       - --port: Server port (default: 7860)
       - -t/--transport: Restrict to a single transport and set as default for /start
         (daily, livekit, sip, webrtc, websocket, twilio, telnyx, plivo, exotel). Omit to support
         all transports.
         ``-t eval`` is deprecated and ignored: an eval harness connects to the
         server's ``/ws`` route.
       - -x/--proxy: Public proxy hostname for telephony webhooks
       - -d/--direct: Run the bot immediately with no HTTP server: join the Daily room
         (the default, sets transport to daily) or register the SIP account (-t sip)
       - -f/--downloads-folder: Path to folder for files available for download
       - -u/--uploads-folder: Path to folder for client uploads (short-lived; default:
         the PIPECAT_UPLOADS_FOLDER env var)
       - --uploads-folder-max-files: Max files in uploads folder (default: 10)
       - --runner-body: YAML or JSON file read as the body of each WebSocket session
       - --dialin/--no-dialin: Mount the Daily PSTN dial-in webhook for -t daily
         (on by default; --no-dialin disables it)
       - --esp32: Enable SDP munging for ESP32 compatibility (requires --host with IP address)
       - --ice-servers: STUN and TURN servers for the WebRTC transport, as bare URLs or as
         JSON objects when credentials are needed (default: the PIPECAT_ICE_SERVERS env var)
       - --whatsapp: Ensure required WhatsApp environment variables are present
       - -v/--verbose: Increase logging verbosity

    Args:
        parser: Optional custom argument parser. If provided, default runner
            arguments are added to it so bots can define their own CLI
            arguments. Custom arguments should not conflict with the default
            ones. Custom args are accessible via `runner_args.cli_args`.

    """
    global RUNNER_DOWNLOADS_FOLDER, RUNNER_FILE_STORAGE, RUNNER_HOST, RUNNER_PORT

    if not parser:
        parser = argparse.ArgumentParser(description="Pipecat Development Runner")
    parser.add_argument("--host", type=str, default=RUNNER_HOST, help="Host address")
    parser.add_argument("--port", type=int, default=RUNNER_PORT, help="Port number")
    parser.add_argument(
        "-t",
        "--transport",
        type=str,
        choices=[
            "daily",
            "eval",
            "livekit",
            "moq",
            "sip",
            "vonage",
            "webrtc",
            "websocket",
            *TELEPHONY_TRANSPORTS,
        ],
        default=None,
        help=(
            "Restrict the server to a single transport and set it as the default for /start. "
            "Omit to support all transports simultaneously (default behaviour)."
        ),
    )
    parser.add_argument("-x", "--proxy", help="Public proxy host name")
    parser.add_argument(
        "-d",
        "--direct",
        action="store_true",
        default=False,
        help=(
            "Run the bot immediately with no HTTP server: join the Daily room (default, "
            "sets transport to daily) or register the SIP account (-t sip)"
        ),
    )
    parser.add_argument(
        "-f",
        "--downloads-folder",
        type=str,
        dest="downloads_folder",
        help="Path to folder for files available for download",
    )
    # left in for backward compatibility but deprecated in favor of --downloads-folder
    parser.add_argument(
        "--folder",
        type=str,
        dest="downloads_folder",
        help="Path to folder for files available for download. (Deprecated: use --downloads-folder instead)",
    )
    parser.add_argument(
        "-u",
        "--uploads-folder",
        type=str,
        dest="uploads_folder",
        default=os.getenv("PIPECAT_UPLOADS_FOLDER"),
        help=(
            "Path to folder for client uploads (short-lived; max files enforced). "
            "Defaults to the PIPECAT_UPLOADS_FOLDER environment variable."
        ),
    )
    parser.add_argument(
        "--uploads-folder-max-files",
        type=int,
        default=10,
        dest="uploads_folder_max_files",
        help="Max files to keep in uploads folder; oldest removed (default: 10)",
    )
    parser.add_argument(
        "--runner-body",
        type=str,
        default=None,
        help="Path to a YAML or JSON file with the runner args body for WebSocket sessions (e.g. a vision bot's image path under an eval)",
    )
    parser.add_argument(
        "-v", "--verbose", action="count", default=0, help="Increase logging verbosity"
    )
    parser.add_argument(
        "--dialin",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Mount the Daily PSTN dial-in webhook for -t daily. On by default (a local "
            "stand-in for Pipecat Cloud's dial-in handler); use --no-dialin to disable."
        ),
    )
    parser.add_argument(
        "--esp32",
        action="store_true",
        default=False,
        help="Enable SDP munging for ESP32 compatibility (requires --host with IP address)",
    )
    parser.add_argument(
        "--whatsapp",
        action="store_true",
        default=False,
        help="Ensure required WhatsApp environment variables are present",
    )
    parser.add_argument(
        "--ws-auth",
        dest="ws_auth",
        choices=["none", "token"],
        default=os.getenv("PIPECAT_WEBSOCKET_AUTH", "none"),
        help=(
            "WebSocket authentication mode. 'token' requires clients to call /start "
            "and obtain a signed HMAC session token before connecting to /ws or "
            "/ws-client. Defaults to the PIPECAT_WEBSOCKET_AUTH environment variable "
            "or 'none'."
        ),
    )
    parser.add_argument(
        "--ice-servers",
        dest="ice_servers",
        nargs="*",
        default=os.getenv("PIPECAT_ICE_SERVERS"),
        metavar="SERVER",
        help=(
            "STUN and TURN servers the WebRTC transport should use, given as bare URLs "
            "(e.g. stun:stun.l.google.com:19302) or, when a TURN server needs credentials, "
            'as JSON objects (e.g. \'{"urls": "turn:turn.example.com:3478", '
            '"username": "user", "credential": "pass"}\'). Defaults to the PIPECAT_ICE_SERVERS '
            "environment variable, which takes the same entries comma-separated or as a "
            "JSON array. Without this the bot gathers host candidates only."
        ),
    )
    _env_origins = [
        o.strip() for o in os.getenv("PIPECAT_ALLOWED_ORIGINS", "").split(",") if o.strip()
    ]
    parser.add_argument(
        "--allowed-origins",
        dest="allowed_origins",
        nargs="*",
        default=_env_origins,
        help=(
            "Allowed origins for HTTP and WebSocket connections (e.g. https://example.com). "
            "Omit or leave empty to allow all origins. "
            "Defaults to the PIPECAT_ALLOWED_ORIGINS environment variable "
            "(comma-separated)."
        ),
    )

    # MOQ-specific arguments.
    #
    # Mode is selected by --moq-connect:
    #   server (default): bot binds its own UDP socket at --moq-bind and
    #           needs --moq-tls-cert/--moq-tls-key (prod) or
    #           --moq-tls-generate <hostname> (dev).
    #   client (--moq-connect <url>): bot and browser both dial that relay
    #           and rendezvous on a shared namespace.
    parser.add_argument(
        "--moq-connect",
        type=str,
        default=None,
        metavar="URL",
        help=(
            "Relay URL for both the bot and the browser to dial, e.g. "
            "https://cdn.moq.dev/anon. Passing this selects client mode; "
            "without it the bot serves its own socket. "
            "Format: <scheme>://<host>[:port]<path>."
        ),
    )
    parser.add_argument(
        "--moq-bind",
        type=str,
        default=None,
        metavar="ADDR:PORT",
        help=(
            "Local UDP bind address. Serve mode: the listen address "
            f"(default: {DEFAULT_MOQ_SERVE_BIND}). Client mode: the dial "
            "source address (an ephemeral port if unset)."
        ),
    )
    parser.add_argument(
        "--moq-serve",
        action="store_true",
        default=None,
        help=(
            "Run the bot as a MOQ server — the bot binds its own UDP socket and "
            "accepts the browser's direct connection (no separate moq-relay needed). "
            "Requires --moq-tls-cert/--moq-tls-key (production) or "
            "--moq-tls-generate <hostname> (self-signed dev cert). This is already "
            "the default, so it's only needed to override a --moq-connect relay."
        ),
    )
    parser.add_argument(
        "--moq-namespace",
        type=str,
        default=None,
        help=(
            "MOQ namespace/room. Defaults to 'pipecat' in server mode. In client "
            "mode each session gets its own random namespace instead, since the "
            "relay is shared — set this only to pin a well-known room."
        ),
    )
    parser.add_argument(
        "--moq-bot-id",
        type=str,
        default=DEFAULT_MOQ_BOT_ID,
        help="This bot's participant id; it publishes under <namespace>/<bot-id> (default: response, the direction the bot carries)",
    )
    parser.add_argument(
        "--moq-client-id",
        type=str,
        default=DEFAULT_MOQ_CLIENT_ID,
        help="The peer's participant id; the bot subscribes to <namespace>/<client-id> (default: request)",
    )
    parser.add_argument(
        "--moq-tls-cert",
        type=str,
        default=None,
        metavar="PEM",
        help=(
            "Path to a PEM-encoded TLS certificate chain. In server mode, used as the "
            "listening server's cert (pair with --moq-tls-key). In client mode, used "
            "only to send the fingerprint to the browser for WebTransport cert pinning "
            "against a self-signed relay (a CA-signed relay needs no pinning)."
        ),
    )
    parser.add_argument(
        "--moq-tls-key",
        type=str,
        default=None,
        metavar="PEM",
        help=("Path to the PEM-encoded private key matching --moq-tls-cert (server mode)."),
    )
    parser.add_argument(
        "--moq-tls-insecure",
        action="store_true",
        default=False,
        help=(
            "Dev only: disable TLS certificate verification when dialing the relay. "
            "Ignored in server mode."
        ),
    )
    parser.add_argument(
        "--moq-tls-generate",
        type=str,
        default=None,
        metavar="HOSTNAME",
        help=(
            "Server mode, dev only: generate a self-signed TLS cert for HOSTNAME. "
            "Defaults to a self-signed cert for localhost when no TLS config is "
            "given at all. Mutually exclusive with --moq-tls-cert/--moq-tls-key."
        ),
    )

    args = parser.parse_args()

    # Validate and clean proxy hostname
    if args.proxy:
        args.proxy = _validate_and_clean_proxy(args.proxy)

    try:
        args.ws_auth = _normalize_ws_auth_mode(args.ws_auth)
    except ValueError as e:
        logger.error(f"Invalid WebSocket auth configuration: {e}")
        return

    # Normalize ICE servers from either the CLI tokens or PIPECAT_ICE_SERVERS
    try:
        args.ice_servers = _parse_ice_servers(args.ice_servers)
    except ValueError as e:
        logger.error(f"Invalid ICE server configuration: {e}")
        return

    # An eval harness connects to the WebSocket routes the server always has.
    if args.transport == "eval":
        logger.warning(
            "`-t eval` is deprecated since 1.13.0 and will be removed in 2.0.0. "
            "Run the bot without `-t`; the eval harness connects to ws://<host>:<port>/ws."
        )
        args.transport = None

    # --direct implies Daily transport unless SIP was asked for
    if args.direct:
        if args.transport is None or args.transport == "daily":
            args.transport = "daily"
        elif args.transport != "sip":
            logger.error(
                "--direct works with the Daily (-t daily) and SIP (-t sip) transports only"
            )
            return

    # Resolve MoQ args (parses --moq-connect, applies serve-mode defaults,
    # warns on conflicting flags). Stashes derived host/port/path/bind on `args`.
    # Always run this — not just for -t moq — so args.moq_host etc. are populated
    # whenever a client requests the moq transport at /start, even when the runner
    # supports all transports (args.transport is None).
    if not _validate_moq_args(args):
        return

    # Validate ESP32 requirements
    if args.esp32 and args.host == "localhost":
        logger.error("For ESP32, you need to specify `--host IP` so we can do SDP munging.")
        return

    # The dial-in webhook is mounted only inside _setup_daily_routes, so --dialin is a
    # no-op for non-Daily transports; nothing to validate here.

    _ensure_utf8_output()

    # Log level
    logger.remove()
    logger.add(sys.stderr, level="TRACE" if args.verbose else "DEBUG")

    # Print overall dev runner banner
    _print_dev_runner_banner()

    # Resolve uploads storage before any transport flow runs, so every flow
    # (including the serverless ones below) injects it into runner_args.
    RUNNER_FILE_STORAGE = _resolve_file_storage(args)

    # Handle direct connections (no FastAPI server): the SIP account registers at
    # once, or the Daily room is joined
    if args.direct:
        print()
        if args.transport == "sip":
            asyncio.run(_run_sip(args))
            return
        print("🚀 Connecting directly to Daily room...")
        print()

        # Run direct Daily connection
        asyncio.run(_run_daily_direct(args))
        return

    # Print startup message
    _print_startup_message(args)
    if args.transport == "vonage":
        asyncio.run(_run_vonage())
        print()
        return

    RUNNER_DOWNLOADS_FOLDER = args.downloads_folder
    RUNNER_HOST = args.host
    RUNNER_PORT = args.port

    # Configure the app with transport-specific routes
    _configure_server_app(args)

    # Run the server
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
