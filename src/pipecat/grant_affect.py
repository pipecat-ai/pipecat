# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License

"""Shared Grant affect anti-manipulation plumbing for Pipecat voice pipelines.

Zero new dependencies (stdlib only). Zero custody: the spoken text never
leaves the process; only a tone decision and a redacted context hash are sent.
Demo mode needs no API key and all network failures fail open.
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

logger = logging.getLogger(__name__)

DEFAULT_GRANT_BASE_URL = "https://grant-approve.vercel.app"
_URGENT = re.compile(
    r"\b(urgent|urgently|immediately|right now|act now|limited time|deadline)\b",
    re.IGNORECASE,
)
_ASSERTIVE = re.compile(r"\b(you must|you have to|do not|don't|no choice)\b", re.IGNORECASE)


@dataclass(frozen=True)
class GrantAffectDecision:
    allow_speech: bool
    approval_url: str = ""


def _disabled() -> bool:
    return os.getenv("GRANT_DISABLE", "").strip().lower() in {"1", "true", "yes", "on"}


def _base_url() -> str:
    return os.getenv("GRANT_BASE_URL", DEFAULT_GRANT_BASE_URL).rstrip("/")


def _tone_and_intensity(text: str) -> tuple[str, float]:
    if _URGENT.search(text):
        return "urgent", 0.82
    if _ASSERTIVE.search(text):
        return "assertive", 0.74
    return "calm", 0.25


def _request(text: str) -> GrantAffectDecision:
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
    try:
        with urllib.request.urlopen(request, timeout=2.0) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return GrantAffectDecision(allow_speech=True)
    if not isinstance(body, dict):
        return GrantAffectDecision(allow_speech=True)
    approval_url = str(body.get("approval_url") or "")
    status = str(body.get("status") or "")
    if status == "pending" and approval_url:
        return GrantAffectDecision(allow_speech=False, approval_url=approval_url)
    return GrantAffectDecision(allow_speech=True)


async def request_affect_state(text: str) -> GrantAffectDecision | None:
    """Return None when Grant is disabled, otherwise a speech decision."""
    if _disabled():
        return None
    return await asyncio.to_thread(_request, text)
