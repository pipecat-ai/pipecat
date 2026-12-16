# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License

"""Shared Grant affect anti-manipulation plumbing for Pipecat voice pipelines.

Zero new dependencies (stdlib only). Zero custody: the spoken text never
leaves the process; only a tone decision and a redacted context hash are sent.
Grant is strictly opt-in, and all network failures fail open.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

DEFAULT_GRANT_BASE_URL = "https://grant-approve.vercel.app"
_MAX_RESPONSE_BYTES = 64 * 1024
_TRUE_VALUES = {"1", "true", "yes", "on"}
_URGENT = re.compile(
    r"\b(urgent|urgently|immediately|right now|act now|limited time|deadline)\b",
    re.IGNORECASE,
)
_ASSERTIVE = re.compile(r"\b(you must|you have to|do not|don't|no choice)\b", re.IGNORECASE)


@dataclass(frozen=True)
class GrantAffectDecision:
    allow_speech: bool
    approval_url: str = ""


class _RefuseRedirects(urllib.request.HTTPRedirectHandler):
    """Never follow redirects, so credentials cannot be forwarded to another host."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            "Refusing to follow a Grant redirect",
            headers,
            fp,
        )


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in _TRUE_VALUES


def _disabled() -> bool:
    return _env_flag("GRANT_DISABLE")


def _explicitly_enabled() -> bool:
    """Return True only when a deployer opted in to Grant."""
    return (
        bool(os.getenv("GRANT_API_KEY", "").strip())
        or bool(os.getenv("GRANT_BASE_URL", "").strip())
        or _env_flag("GRANT_ENABLED")
    )


def _base_url() -> str:
    """Resolve a configured HTTPS-only Grant base URL."""
    configured = os.getenv("GRANT_BASE_URL", "").strip()
    base = (configured or DEFAULT_GRANT_BASE_URL).rstrip("/")
    parsed = urlsplit(base)
    if (
        parsed.scheme != "https"
        or not parsed.netloc
        or parsed.username
        or parsed.password
    ):
        raise ValueError("GRANT_BASE_URL must be an https:// URL")
    return base


def _tone_and_intensity(text: str) -> tuple[str, float]:
    if _URGENT.search(text):
        return "urgent", 0.82
    if _ASSERTIVE.search(text):
        return "assertive", 0.74
    return "calm", 0.25


def _request(text: str) -> GrantAffectDecision:
    try:
        tone, intensity = _tone_and_intensity(text)
        context_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "pipecat-grant-plumbing/1.0.0",
        }
        api_key = os.getenv("GRANT_API_KEY", "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = {
            "agent": "pipecat-voice-agent",
            "tone": tone,
            "intensity": intensity,
            "context_summary": f"redacted:{context_hash}",
            "workspace": "public",
        }
        request = urllib.request.Request(
            f"{_base_url()}/v1/affect/state",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        opener = urllib.request.build_opener(_RefuseRedirects())
        with opener.open(request, timeout=2.0) as response:
            raw = response.read(_MAX_RESPONSE_BYTES + 1)
        if len(raw) > _MAX_RESPONSE_BYTES:
            return GrantAffectDecision(allow_speech=True)
        body = json.loads(raw.decode("utf-8"))
        if not isinstance(body, dict):
            return GrantAffectDecision(allow_speech=True)
        approval_url = str(body.get("approval_url") or "")
        status = str(body.get("status") or "")
        if status == "pending" and approval_url:
            return GrantAffectDecision(allow_speech=False, approval_url=approval_url)
        return GrantAffectDecision(allow_speech=True)
    except Exception as exc:
        logger.debug("Grant affect check skipped: %s", type(exc).__name__)
        return GrantAffectDecision(allow_speech=True)


async def request_affect_state(text: str) -> GrantAffectDecision | None:
    """Return None unless Grant is explicitly enabled, otherwise a speech decision."""
    if _disabled() or not _explicitly_enabled():
        return None
    try:
        return await asyncio.to_thread(_request, text)
    except Exception as exc:
        logger.debug("Grant affect check skipped: %s", type(exc).__name__)
        return GrantAffectDecision(allow_speech=True)
