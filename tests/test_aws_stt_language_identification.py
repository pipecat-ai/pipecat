#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for AWS Transcribe automatic language identification."""

import asyncio
from urllib.parse import parse_qsl, urlsplit

import pytest
from websockets.protocol import State

from pipecat.frames.frames import (
    ErrorFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
)
from pipecat.services.aws.stt import AWSTranscribeSTTService
from pipecat.services.aws.utils import get_presigned_url
from pipecat.tests.utils import WaitUntilFrame, run_test
from pipecat.transcriptions.language import Language
from pipecat.utils.errors import ErrorCategory

Settings = AWSTranscribeSTTService.Settings

CREDENTIALS = {"access_key": "key-id", "secret_key": "secret", "session_token": None}

LANGUAGE_PARAMS = {
    "language_code",
    "identify_language",
    "identify_multiple_languages",
    "language_options",
    "preferred_language",
}


class FakeWebsocket:
    """An AWS Transcribe connection that answers the first audio with ``replies``."""

    def __init__(self, replies):
        self.state = State.OPEN
        self.replies = list(replies)
        self.incoming = asyncio.Queue()
        self.waiting = False

    @property
    def answered(self) -> bool:
        """Whether the service has handled every reply and waits for the next message."""
        return not self.replies and self.incoming.empty() and self.waiting

    async def send(self, message):
        if isinstance(message, bytes):
            for reply in self.replies:
                self.incoming.put_nowait(reply)
            self.replies = []

    async def close(self):
        self.state = State.CLOSED
        self.incoming.put_nowait(None)

    async def __aiter__(self):
        while True:
            self.waiting = True
            message = await self.incoming.get()
            self.waiting = False
            if message is None:
                return
            yield message


class FakeAWS:
    """Records the language parameters of every connection AWS Transcribe receives."""

    def __init__(self, monkeypatch, replies=()):
        self.replies = replies
        self.connections = []
        self.websockets: list[FakeWebsocket] = []
        monkeypatch.setattr("pipecat.services.aws.stt.get_presigned_url", self.presigned_url)
        monkeypatch.setattr(
            "pipecat.services.websocket_service.websocket_connect", self.websocket_connect
        )
        # The fake connection carries decoded payloads.
        monkeypatch.setattr(
            "pipecat.services.aws.stt.decode_event",
            lambda message: ({":message-type": "event"}, message),
        )

    def presigned_url(self, **kwargs):
        self.connections.append({k: v for k, v in kwargs.items() if k in LANGUAGE_PARAMS})
        return get_presigned_url(**kwargs)

    async def websocket_connect(self, url, **kwargs):
        self.websockets.append(FakeWebsocket(self.replies))
        return self.websockets[-1]


def _service(**settings) -> AWSTranscribeSTTService:
    return AWSTranscribeSTTService(
        api_key="secret",
        aws_access_key_id="key-id",
        region="us-east-1",
        settings=Settings(**settings),
    )


async def _language_params(monkeypatch, **settings) -> dict:
    """The language parameters the service connects with."""
    aws = FakeAWS(monkeypatch)
    await run_test(_service(**settings), frames_to_send=[])
    return aws.connections[0]


def _query(url: str) -> list[tuple[str, str]]:
    return parse_qsl(urlsplit(url).query)


def test_presigned_url_identifies_language_among_options():
    url = get_presigned_url(
        region="us-east-1",
        credentials=CREDENTIALS,
        identify_language=True,
        language_options=["en-US", "es-US"],
        preferred_language="es-US",
    )

    params = dict(_query(url))
    assert params["identify-language"] == "true"
    assert params["language-options"] == "en-US,es-US"
    assert params["preferred-language"] == "es-US"
    assert "language-code" not in params
    assert "identify-multiple-languages" not in params


def test_presigned_url_keeps_signed_parameters_in_name_order():
    url = get_presigned_url(
        region="us-east-1",
        credentials=CREDENTIALS,
        identify_multiple_languages=True,
        language_options=["en-US", "es-US"],
        preferred_language="en-US",
        show_speaker_label=True,
    )

    # SigV4 signs the query with its parameters sorted; the signature comes last.
    names = [name for name, _ in _query(url)][:-1]
    assert names == sorted(names)


@pytest.mark.asyncio
async def test_configured_language_is_sent_without_language_options(monkeypatch):
    assert await _language_params(monkeypatch, language=Language.ES) == {"language_code": "es-ES"}


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        (
            dict(language_options=[Language.EN, Language.ES]),
            {
                "identify_language": True,
                "identify_multiple_languages": False,
                "language_options": ["en-US", "es-ES"],
                "preferred_language": None,
            },
        ),
        (
            dict(
                language_options=[Language.EN, Language.ES_US],
                identify_multiple_languages=True,
                preferred_language=Language.ES_US,
            ),
            {
                "identify_language": False,
                "identify_multiple_languages": True,
                "language_options": ["en-US", "es-US"],
                "preferred_language": "es-US",
            },
        ),
        (
            # Language.EN and Language.EN_US both resolve to en-US.
            dict(language_options=[Language.EN, Language.EN_US, Language.FR]),
            {
                "identify_language": True,
                "identify_multiple_languages": False,
                "language_options": ["en-US", "fr-FR"],
                "preferred_language": None,
            },
        ),
    ],
)
@pytest.mark.asyncio
async def test_language_options_replace_the_configured_language(monkeypatch, settings, expected):
    assert await _language_params(monkeypatch, language=Language.DE, **settings) == expected


@pytest.mark.parametrize(
    ("settings", "match"),
    [
        (dict(identify_multiple_languages=True), "identify_multiple_languages requires"),
        (dict(preferred_language=Language.EN), "preferred_language requires"),
        (dict(language_options=[Language.EN]), "at least two"),
        (dict(language_options=[Language.EN, Language.EN_US]), "at least two"),
        (
            dict(language_options=[Language.EN, Language.ES], preferred_language=Language.FR),
            "must be one of language_options",
        ),
    ],
)
def test_conflicting_settings_fail_at_construction(settings, match):
    with pytest.raises(ValueError, match=match):
        _service(**settings)


@pytest.mark.asyncio
async def test_preferred_language_matches_options_by_aws_code(monkeypatch):
    # The listed Language.EN and the preferred Language.EN_US are both en-US to AWS.
    params = await _language_params(
        monkeypatch,
        language_options=[Language.EN, Language.ES],
        preferred_language=Language.EN_US,
    )

    assert params["preferred_language"] == "en-US"


@pytest.mark.asyncio
async def test_runtime_update_turns_language_identification_on_and_reconnects(monkeypatch):
    aws = FakeAWS(monkeypatch)
    service = _service()

    await run_test(
        service,
        frames_to_send=[
            STTUpdateSettingsFrame(
                delta=Settings(
                    language_options=[Language.EN, Language.ES], preferred_language=Language.ES
                )
            )
        ],
    )

    assert len(aws.connections) == 2
    assert aws.connections[1]["language_options"] == ["en-US", "es-ES"]
    assert aws.connections[1]["preferred_language"] == "es-ES"


@pytest.mark.asyncio
async def test_runtime_update_is_checked_against_the_settings_it_joins(monkeypatch):
    aws = FakeAWS(monkeypatch)
    service = _service(language_options=[Language.EN, Language.ES])

    await run_test(
        service,
        frames_to_send=[STTUpdateSettingsFrame(delta=Settings(preferred_language=Language.ES))],
    )

    assert service.settings.preferred_language == Language.ES
    assert aws.connections[-1]["preferred_language"] == "es-ES"


@pytest.mark.asyncio
async def test_conflicting_runtime_update_is_rejected_whole(monkeypatch):
    aws = FakeAWS(monkeypatch)
    service = _service(language_options=[Language.EN, Language.ES], preferred_language=Language.ES)

    # Dropping the options while the preferred language is still set conflicts,
    # so the stability change in the same delta is not applied either.
    _, up = await run_test(
        service,
        frames_to_send=[
            STTUpdateSettingsFrame(
                delta=Settings(language_options=None, partial_results_stability="low")
            )
        ],
    )

    assert len(aws.connections) == 1
    errors = [frame for frame in up if isinstance(frame, ErrorFrame)]
    assert len(errors) == 1
    assert "preferred_language requires" in errors[0].error
    assert errors[0].category is ErrorCategory.APPLICATION
    assert service.settings.language_options == [Language.EN, Language.ES]
    assert service.settings.partial_results_stability == "high"


@pytest.mark.asyncio
async def test_runtime_update_turns_language_identification_off(monkeypatch):
    aws = FakeAWS(monkeypatch)
    service = _service(
        language=Language.FR,
        language_options=[Language.EN, Language.ES],
        preferred_language=Language.ES,
    )

    await run_test(
        service,
        frames_to_send=[
            STTUpdateSettingsFrame(delta=Settings(language_options=None, preferred_language=None))
        ],
    )

    assert aws.connections[1:] == [{"language_code": "fr-FR"}]


def _result(transcript: str, is_partial: bool, language_code: str | None) -> dict:
    result = {"IsPartial": is_partial, "Alternatives": [{"Transcript": transcript}]}
    if language_code:
        result["LanguageCode"] = language_code
    return {"Transcript": {"Results": [result]}}


async def _transcription_frames(service, payloads, monkeypatch):
    aws = FakeAWS(monkeypatch, replies=payloads)
    audio = InputAudioRawFrame(audio=b"\x00" * 320, sample_rate=16000, num_channels=1)

    down, _ = await run_test(
        service,
        frames_to_send=[
            audio,
            WaitUntilFrame(condition=lambda: aws.websockets and aws.websockets[0].answered),
        ],
    )

    return [
        frame
        for frame in down
        if isinstance(frame, (InterimTranscriptionFrame, TranscriptionFrame))
    ]


@pytest.mark.asyncio
async def test_frames_carry_the_identified_language(monkeypatch):
    service = _service(language_options=[Language.EN, Language.ES])

    frames = await _transcription_frames(
        service,
        [_result("Hola", True, "es-US"), _result("Hola.", False, "es-US")],
        monkeypatch,
    )

    assert [(type(f), f.language) for f in frames] == [
        (InterimTranscriptionFrame, "es-US"),
        (TranscriptionFrame, "es-US"),
    ]


@pytest.mark.asyncio
async def test_frames_carry_the_configured_language_without_identification(monkeypatch):
    service = _service(language=Language.FR)

    frames = await _transcription_frames(service, [_result("Bonjour.", False, None)], monkeypatch)

    assert [f.language for f in frames] == ["fr-FR"]
