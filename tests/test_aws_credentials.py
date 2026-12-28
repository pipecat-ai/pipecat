#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for AWS credential resolution and renewal."""

import asyncio
import datetime
import os
import unittest
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlparse

import pytest
from aiobotocore.credentials import AioRefreshableCredentials
from aiobotocore.session import AioSession
from botocore.exceptions import BotoCoreError
from websockets.protocol import State

from pipecat.frames.frames import ErrorFrame, LLMContextFrame, STTUpdateSettingsFrame, TTSSpeakFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.aws.agent_core import AWSAgentCoreProcessor
from pipecat.services.aws.llm import AWSBedrockLLMService
from pipecat.services.aws.stt import AWSTranscribeSTTService
from pipecat.services.aws.tts import AWSPollyTTSService
from pipecat.services.aws.utils import AWSCredentials, resolve_credentials
from pipecat.tests.utils import WaitUntilFrame, run_test
from pipecat.transcriptions.language import Language


class TestResolveCredentials(unittest.TestCase):
    """Tests for resolve_credentials() fallback chain."""

    def test_explicit_credentials_take_priority(self):
        """Explicit parameters override env vars and botocore chain."""
        result = resolve_credentials(
            aws_access_key_id="explicit-key",
            aws_secret_access_key="explicit-secret",
            aws_session_token="explicit-token",
            region="eu-west-1",
        )
        self.assertEqual(result.access_key, "explicit-key")
        self.assertEqual(result.secret_key, "explicit-secret")
        self.assertEqual(result.session_token, "explicit-token")
        self.assertEqual(result.region, "eu-west-1")

    @patch.dict(
        os.environ,
        {
            "AWS_ACCESS_KEY_ID": "env-key",
            "AWS_SECRET_ACCESS_KEY": "env-secret",
            "AWS_SESSION_TOKEN": "env-token",
            "AWS_REGION": "ap-southeast-2",
        },
    )
    def test_env_vars_fallback(self):
        """Environment variables are used when explicit params are None."""
        result = resolve_credentials()
        self.assertEqual(result.access_key, "env-key")
        self.assertEqual(result.secret_key, "env-secret")
        self.assertEqual(result.session_token, "env-token")
        self.assertEqual(result.region, "ap-southeast-2")

    @patch.dict(
        os.environ,
        {
            "AWS_ACCESS_KEY_ID": "env-key",
            "AWS_SECRET_ACCESS_KEY": "env-secret",
        },
    )
    def test_explicit_overrides_env(self):
        """Explicit params win over environment variables."""
        result = resolve_credentials(
            aws_access_key_id="override-key",
            aws_secret_access_key="override-secret",
        )
        self.assertEqual(result.access_key, "override-key")
        self.assertEqual(result.secret_key, "override-secret")

    @patch.dict(os.environ, {}, clear=True)
    def test_partial_explicit_credentials_do_not_mix_with_botocore_chain(self):
        """Partial explicit credentials are not completed from ambient botocore credentials."""
        mock_frozen = MagicMock()
        mock_frozen.access_key = "ambient-key"
        mock_frozen.secret_key = "ambient-secret"
        mock_frozen.token = "ambient-token"

        mock_creds = MagicMock()
        mock_creds.get_frozen_credentials.return_value = mock_frozen

        mock_session = MagicMock()
        mock_session.get_credentials.return_value = mock_creds

        with patch("botocore.session.Session", return_value=mock_session) as mock_session_cls:
            result = resolve_credentials(aws_access_key_id="explicit-key")

        self.assertEqual(result.access_key, "explicit-key")
        self.assertIsNone(result.secret_key)
        mock_session_cls.assert_not_called()

    @patch.dict(os.environ, {}, clear=True)
    def test_no_keys_when_nothing_configured(self):
        """With nothing configured, no keys are returned and the default chain isn't read."""
        with patch("botocore.session.Session") as mock_session_cls:
            result = resolve_credentials()

        self.assertIsNone(result.access_key)
        self.assertIsNone(result.secret_key)
        self.assertIsNone(result.session_token)
        mock_session_cls.assert_not_called()

    @patch.dict(os.environ, {}, clear=True)
    def test_default_region(self):
        """Default region is us-east-1 when nothing is specified."""
        result = resolve_credentials(
            aws_access_key_id="key",
            aws_secret_access_key="secret",
        )
        self.assertEqual(result.region, "us-east-1")

    def test_returns_aws_credentials_dataclass(self):
        """Result is an AWSCredentials instance."""
        result = resolve_credentials(
            aws_access_key_id="key",
            aws_secret_access_key="secret",
        )
        self.assertIsInstance(result, AWSCredentials)


def _renewing_credentials() -> AioRefreshableCredentials:
    """Temporary credentials that are always near expiry, so every use renews them."""
    renewals = 0

    async def renew():
        nonlocal renewals
        renewals += 1
        expiry = datetime.datetime.now(datetime.UTC) + datetime.timedelta(seconds=1)
        return {
            "access_key": f"key-{renewals}",
            "secret_key": f"secret-{renewals}",
            "token": f"token-{renewals}",
            "expiry_time": expiry.isoformat(),
        }

    return AioRefreshableCredentials(
        access_key="key-0",
        secret_key="secret-0",
        token="token-0",
        expiry_time=datetime.datetime.now(datetime.UTC),
        refresh_using=renew,
        method="test",
    )


class RequestCaptured(BotoCoreError):
    """Raised in place of sending a request, once its signature is recorded."""

    fmt = "request captured"


class DefaultChainSession(AioSession):
    """An aiobotocore session whose default chain hands out ``credentials``.

    Its clients record the keys each request is signed with and send nothing.

    Args:
        credentials: What the default chain returns, or None for no credentials.
    """

    def __init__(self, credentials: AioRefreshableCredentials | None):
        super().__init__()
        self.credentials = credentials
        self.signed: list[tuple[str, str]] = []
        self.register("before-send", self.capture)

    async def get_credentials(self):
        return self.credentials

    def capture(self, request, **kwargs):
        """Record the access key and session token a request is signed with."""
        authorization = request.headers["Authorization"].decode()
        access_key = authorization.split("Credential=")[1].split("/")[0]
        self.signed.append((access_key, request.headers["X-Amz-Security-Token"].decode()))
        raise RequestCaptured()


@pytest.fixture
def no_configured_keys(monkeypatch):
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.delenv(name, raising=False)


def _context_frame() -> LLMContextFrame:
    return LLMContextFrame(LLMContext(messages=[{"role": "user", "content": "Hello"}]))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "make_service,make_frame",
    [
        (lambda: AWSBedrockLLMService(), _context_frame),
        # A request that fails leaves its audio context to time out.
        (lambda: AWSPollyTTSService(stop_frame_timeout_s=0.05), lambda: TTSSpeakFrame("Hello")),
        (
            lambda: AWSAgentCoreProcessor(
                agentArn="arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/test"
            ),
            _context_frame,
        ),
    ],
    ids=["bedrock", "polly", "agentcore"],
)
async def test_clients_sign_with_renewed_default_chain_credentials(
    no_configured_keys, make_service, make_frame
):
    """Without configured keys, each request signs with the session's current credentials."""
    session = DefaultChainSession(_renewing_credentials())
    # The default chain has credentials while the service is built, so a copy
    # taken then would be what every client signs with.
    snapshot = MagicMock(access_key="snapshot", secret_key="snapshot", token="snapshot")
    with (
        patch("botocore.session.Session") as session_cls,
        patch("aiobotocore.session.get_session", return_value=session),
    ):
        session_cls.return_value.get_credentials.return_value.get_frozen_credentials.return_value = snapshot
        service = make_service()

    await run_test(
        service,
        frames_to_send=[
            make_frame(),
            WaitUntilFrame(condition=lambda: len(session.signed) == 1),
            make_frame(),
            WaitUntilFrame(condition=lambda: len(session.signed) == 2),
        ],
    )

    assert session.signed == [("key-1", "token-1"), ("key-2", "token-2")]


class FakeTranscribeConnection:
    """An AWS Transcribe connection that stays open until it is closed."""

    def __init__(self):
        self.state = State.OPEN
        self.closed = asyncio.Event()

    async def send(self, message: str | bytes):
        pass

    async def close(self):
        self.state = State.CLOSED
        self.closed.set()

    async def __aiter__(self):
        await self.closed.wait()
        return
        yield


def _signed_with(url: str) -> tuple[str, str | None]:
    """The access key and session token a presigned URL is signed with."""
    query = parse_qs(urlparse(url).query)
    access_key = query["X-Amz-Credential"][0].split("/")[0]
    token = query.get("X-Amz-Security-Token", [None])[0]
    return access_key, token


@pytest.fixture
def transcribe_urls(monkeypatch) -> list[str]:
    """Connect AWS Transcribe to fake connections, returning the URLs it connects to."""
    urls = []

    async def websocket_connect(url, **kwargs):
        urls.append(url)
        return FakeTranscribeConnection()

    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", websocket_connect)
    return urls


@pytest.mark.asyncio
async def test_transcribe_signs_each_connection_with_current_keys(
    no_configured_keys, transcribe_urls
):
    """Without configured keys, Transcribe signs every connection with renewed keys."""
    service = AWSTranscribeSTTService(
        settings=AWSTranscribeSTTService.Settings(language=Language.EN)
    )
    session = DefaultChainSession(_renewing_credentials())

    with patch("aiobotocore.session.get_session", return_value=session):
        _, up_frames = await run_test(
            service,
            frames_to_send=[
                STTUpdateSettingsFrame(delta=AWSTranscribeSTTService.Settings(language=Language.ES))
            ],
        )

    assert [f for f in up_frames if isinstance(f, ErrorFrame)] == []

    assert [_signed_with(url) for url in transcribe_urls] == [
        ("key-1", "token-1"),
        ("key-2", "token-2"),
    ]


@pytest.mark.asyncio
async def test_transcribe_signs_with_configured_keys_as_given(no_configured_keys, transcribe_urls):
    """Configured keys are used without consulting the default chain."""
    service = AWSTranscribeSTTService(
        api_key="secret", aws_access_key_id="key", aws_session_token="token"
    )

    with patch("aiobotocore.session.get_session") as get_session:
        _, up_frames = await run_test(service, frames_to_send=[])

    assert [f for f in up_frames if isinstance(f, ErrorFrame)] == []
    assert [_signed_with(url) for url in transcribe_urls] == [("key", "token")]
    get_session.assert_not_called()


@pytest.mark.asyncio
async def test_transcribe_without_any_credentials_reports_an_error(
    no_configured_keys, transcribe_urls
):
    """With no keys anywhere, connecting fails with a clear error."""
    service = AWSTranscribeSTTService()

    with patch("aiobotocore.session.get_session", return_value=DefaultChainSession(None)):
        _, up_frames = await run_test(service, frames_to_send=[])

    assert transcribe_urls == []
    assert isinstance(up_frames[0], ErrorFrame)
    assert up_frames[0].error == (
        "Unable to connect to AWS Transcribe: "
        "No AWS credentials found in the parameters, environment or chain."
    )


if __name__ == "__main__":
    unittest.main()
