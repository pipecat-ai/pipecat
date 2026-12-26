#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for custom http_client support in OpenAI TTS and Whisper-based STT services."""

import unittest
from unittest.mock import patch

from openai import DEFAULT_TIMEOUT, DefaultAsyncHttpxClient

from pipecat.services.groq.stt import GroqSTTService
from pipecat.services.openai.stt import OpenAISTTService
from pipecat.services.openai.tts import OpenAITTSService
from tests.openai_http_helpers import ASYNC_CLIENT, http

# The SDK adopts a caller-supplied client as-is and derives its request timeout from it.
CUSTOM_TIMEOUT = http.Timeout(60.0, connect=10.0)


def make_http_client() -> DefaultAsyncHttpxClient:
    return DefaultAsyncHttpxClient(timeout=CUSTOM_TIMEOUT)


class TestOpenAIHttpClient(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # Every request the SDK sends, with the HTTP client that sent it.
        self.sent = []

        async def send(client, request, **kwargs):
            self.sent.append((client, request))
            if request.url.path.endswith("/audio/speech"):
                return http.Response(200, content=b"\x00\x00" * 100, request=request)
            return http.Response(200, json={"text": "hello"}, request=request)

        patcher = patch.object(ASYNC_CLIENT, "send", autospec=True, side_effect=send)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def synthesize(self, service: OpenAITTSService):
        async for _ in service.run_tts("hello", "context-1"):
            pass

    async def transcribe(self, service: OpenAISTTService | GroqSTTService):
        async for _ in service.run_stt(b"audio"):
            pass

    def assert_sent_with(self, client):
        self.assertEqual(len(self.sent), 1)
        sent_client, request = self.sent[0]
        self.assertIs(sent_client, client)
        self.assertEqual(request.extensions["timeout"], CUSTOM_TIMEOUT.as_dict())

    def assert_sent_with_sdk_client(self):
        self.assertEqual(len(self.sent), 1)
        sent_client, request = self.sent[0]
        self.assertIsInstance(sent_client, ASYNC_CLIENT)
        self.assertEqual(request.extensions["timeout"], DEFAULT_TIMEOUT.as_dict())

    async def test_openai_tts_uses_custom_http_client(self):
        async with make_http_client() as http_client:
            service = OpenAITTSService(api_key="test-key", http_client=http_client)
            await self.synthesize(service)
            self.assert_sent_with(http_client)

    async def test_openai_stt_uses_custom_http_client(self):
        async with make_http_client() as http_client:
            service = OpenAISTTService(api_key="test-key", http_client=http_client)
            await self.transcribe(service)
            self.assert_sent_with(http_client)

    async def test_groq_stt_uses_custom_http_client(self):
        async with make_http_client() as http_client:
            service = GroqSTTService(api_key="test-key", http_client=http_client)
            await self.transcribe(service)
            self.assert_sent_with(http_client)

    async def test_openai_tts_defaults_to_sdk_client(self):
        service = OpenAITTSService(api_key="test-key")
        await self.synthesize(service)
        self.assert_sent_with_sdk_client()

    async def test_openai_stt_defaults_to_sdk_client(self):
        service = OpenAISTTService(api_key="test-key")
        await self.transcribe(service)
        self.assert_sent_with_sdk_client()
