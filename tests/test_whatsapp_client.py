#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for WhatsApp webhook verification."""

import pytest

pytest.importorskip("aiortc")

from pipecat.transports.whatsapp.client import WhatsAppClient


def _client() -> WhatsAppClient:
    # The session is only used for API calls, which these tests don't make.
    return WhatsAppClient(whatsapp_token="token", phone_number_id="123", session=None)  # type: ignore[arg-type]


def _params(verify_token: str) -> dict[str, str]:
    return {
        "hub.mode": "subscribe",
        "hub.challenge": "1158201444",
        "hub.verify_token": verify_token,
    }


@pytest.mark.asyncio
async def test_verify_webhook_returns_challenge_for_matching_token():
    result = await _client().handle_verify_webhook_request(_params("s3cret"), "s3cret")
    assert result == 1158201444


@pytest.mark.asyncio
@pytest.mark.parametrize("verify_token", ["wrong", "s3cre", "s3crett", "s3crét"])
async def test_verify_webhook_rejects_other_tokens(verify_token):
    with pytest.raises(ValueError, match="token mismatch"):
        await _client().handle_verify_webhook_request(_params(verify_token), "s3cret")


@pytest.mark.asyncio
async def test_verify_webhook_accepts_non_ascii_token():
    result = await _client().handle_verify_webhook_request(_params("clé"), "clé")
    assert result == 1158201444
