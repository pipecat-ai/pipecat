#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Resolve a session-start bot URL into the session's WebSocket URL and headers.

A bot URL may be an ``http(s)://`` session-start endpoint, such as a Pipecat
Cloud agent's ``/start`` route, instead of a WebSocket URL. The harness then
POSTs to it before each scenario's connection, authenticating with an API key,
and connects to the ``wsUrl`` the response carries, sending its one-time
``token`` as the connection's ``Authorization`` header. Each scenario gets a
fresh session and a fresh token, so one key covers a whole run.
"""

import os
from urllib.parse import urlparse

import aiohttp

START_KEY_ENV = "PIPECAT_PUBLIC_KEY"

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class EvalStartError(OSError):
    """A session-start URL could not be turned into a WebSocket session."""


def is_local_url(url: str) -> bool:
    """Whether ``url`` points at this machine, where cleartext carries no credential risk."""
    return urlparse(url).hostname in _LOCAL_HOSTS


def is_start_url(url: str) -> bool:
    """Whether ``url`` is a session-start endpoint rather than a WebSocket URL."""
    return url.startswith(("http://", "https://"))


async def start_session(
    url: str, api_key: str | None = None, body: dict | None = None
) -> tuple[str, dict[str, str]]:
    """Start a session at ``url`` and return its WebSocket URL and connection headers.

    Args:
        url: The session-start endpoint, POSTed with ``{"transport": "websocket"}``.
        api_key: Bearer key for the POST; ``None`` reads ``PIPECAT_PUBLIC_KEY``.
        body: The bot's runner-args body, sent as the request's ``body`` field —
            how a deployed bot gets what a spawned bot gets via ``--runner-body``.

    Returns:
        The response's ``wsUrl``, and the headers the connection sends: the
        response's ``token`` as ``Authorization``, or none when it has no token.

    Raises:
        EvalStartError: No key, a cleartext remote URL, a failed request, or a
            response without ``wsUrl``.
    """
    key = api_key or os.environ.get(START_KEY_ENV)
    if not key:
        raise EvalStartError(
            f"a session-start bot URL needs a key: pass --bot-key or export {START_KEY_ENV}"
        )
    if url.startswith("http://") and not is_local_url(url):
        raise EvalStartError(
            f"{url}: a remote session-start URL sends the key in cleartext; use https://"
        )
    request: dict = {"transport": "websocket"}
    if body:
        request["body"] = body
    try:
        async with aiohttp.ClientSession() as http:
            async with http.post(
                url,
                headers={"Authorization": f"Bearer {key}"},
                json=request,
            ) as response:
                if response.status >= 400:
                    detail = (await response.text())[:300]
                    raise EvalStartError(f"{url} answered {response.status}: {detail}")
                try:
                    answer = await response.json(content_type=None)
                except ValueError as e:
                    raise EvalStartError(f"{url} answered with invalid JSON: {e}") from e
    except aiohttp.ClientError as e:
        raise EvalStartError(f"POST {url} failed: {e}") from e
    ws_url = answer.get("wsUrl") if isinstance(answer, dict) else None
    if not ws_url:
        raise EvalStartError(f"{url} answered without a wsUrl")
    token = answer.get("token")
    if token and ws_url.startswith("ws://") and not is_local_url(ws_url):
        raise EvalStartError(
            f"{url} answered with a remote ws:// URL and a token, which would send the "
            "token in cleartext; the endpoint must return wss://"
        )
    return ws_url, {"Authorization": f"Bearer {token}"} if token else {}
