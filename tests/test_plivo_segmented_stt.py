#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for PlivoHttpSTTService."""

import json

import pytest

from pipecat import version as pipecat_version
from pipecat.frames.frames import ErrorFrame, STTUpdateSettingsFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.plivo.stt import PlivoHttpSTTService
from pipecat.transcriptions.language import Language
from pipecat.utils.errors import ErrorCategory

FIVE_LANGUAGES = [Language.EN, Language.HI, Language.TA, Language.TE, Language.KN]


class _FakeSession:
    """A fake aiohttp session that gives one response."""

    def __init__(self, status: int = 200, body: str = ""):
        self.status = status
        self.body = body
        self.requests: list[tuple] = []

    def post(self, url, *, params, data, headers):
        self.requests.append((url, params, data, headers))
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *error):
        return False

    async def text(self, errors: str = "strict") -> str:
        return self.body

    async def json(self, content_type=None):
        return json.loads(self.body)


def _service(session: _FakeSession, **options) -> PlivoHttpSTTService:
    return PlivoHttpSTTService(
        auth_id="MA_TEST", auth_token="secret", aiohttp_session=session, **options
    )


async def _transcribe(session: _FakeSession, **options) -> list:
    return [frame async for frame in _service(session, **options).run_stt(b"RIFF")]


@pytest.mark.asyncio
async def test_batch_posts_the_segment_and_reads_the_transcript():
    body = {"request_id": "request-1", "channels": [{"transcript": "hello", "words": []}]}
    session = _FakeSession(body=json.dumps(body))

    (frame,) = await _transcribe(session)

    assert (frame.text, frame.language, frame.result) == ("hello", Language.EN, body)
    url, params, data, headers = session.requests[0]
    assert url == "https://api.plivo.com/v1/Account/MA_TEST/STT/"
    assert params == {"model": "mayna-v1", "language": "en"}
    assert data == b"RIFF"
    assert headers["Content-Type"] == "audio/wav"
    assert headers["User-Agent"] == f"pipecat/{pipecat_version()}"
    assert headers["Authorization"].startswith("Basic ")


@pytest.mark.asyncio
async def test_batch_sends_a_language_list_and_reads_the_matched_language():
    session = _FakeSession(
        body=json.dumps({"language": "ta", "channels": [{"transcript": "vanakkam"}]})
    )
    settings = PlivoHttpSTTService.Settings(languages=[Language.EN, Language.TA])

    (frame,) = await _transcribe(session, settings=settings)

    assert frame.language == Language.TA
    assert session.requests[0][1] == {
        "model": "mayna-v1",
        "language": "multi",
        "languages": "en,ta",
    }


@pytest.mark.parametrize(
    "body",
    [
        '{"channels": [{"transcript": " "}]}',
        '{"channels": [null]}',
        '{"channels": []}',
        "{}",
    ],
)
@pytest.mark.asyncio
async def test_batch_reply_without_a_transcript_yields_nothing(body):
    assert await _transcribe(_FakeSession(body=body)) == []


@pytest.mark.parametrize(
    "status,body,category",
    [(401, "no", ErrorCategory.AUTHENTICATION), (503, "", ErrorCategory.SERVER)],
)
@pytest.mark.asyncio
async def test_batch_refusal_is_an_error_with_its_status(status, body, category):
    (frame,) = await _transcribe(_FakeSession(status, body))

    assert isinstance(frame, ErrorFrame)
    assert f"status {status}" in frame.error
    assert frame.category == category


@pytest.mark.parametrize("body", ["<html>", "null", "[]"])
@pytest.mark.asyncio
async def test_batch_reply_that_is_not_a_json_object_is_an_error(body):
    (frame,) = await _transcribe(_FakeSession(body=body))

    assert isinstance(frame, ErrorFrame)


@pytest.mark.asyncio
async def test_keyterms_are_sent():
    session = _FakeSession(body="{}")
    settings = PlivoHttpSTTService.Settings(keyterms=["Siobhan", "Koramangala"])

    await _transcribe(session, settings=settings)

    assert session.requests[0][1]["keyterm"] == "Siobhan,Koramangala"


@pytest.mark.asyncio
async def test_a_language_list_sends_each_code_once_and_up_to_four():
    session = _FakeSession(body="{}")
    english = [Language.EN, Language.EN_US, Language.EN_IN]

    await _transcribe(session, settings=PlivoHttpSTTService.Settings(languages=english))

    assert session.requests[0][1]["languages"] == "en"
    with pytest.raises(ValueError, match="up to 4"):
        _service(session, settings=PlivoHttpSTTService.Settings(languages=FIVE_LANGUAGES))


@pytest.mark.asyncio
async def test_a_bad_language_update_is_refused_and_the_old_settings_stay():
    session = _FakeSession(body=json.dumps({"channels": [{"transcript": "hi"}]}))
    service = _service(session)
    pushed = []

    async def capture(frame, direction=None):
        pushed.append(frame)

    service.push_frame = capture
    delta = PlivoHttpSTTService.Settings(languages=FIVE_LANGUAGES)

    await service.process_frame(STTUpdateSettingsFrame(delta=delta), FrameDirection.DOWNSTREAM)
    (frame,) = [frame async for frame in service.run_stt(b"RIFF")]

    assert (frame.text, session.requests[0][1]["language"]) == ("hi", "en")
    assert "up to 4" in pushed[0].error


@pytest.mark.asyncio
async def test_an_update_during_a_request_does_not_relabel_its_transcript():
    class _UpdatedMidRequest(_FakeSession):
        async def json(self, content_type=None):
            delta = PlivoHttpSTTService.Settings(language=Language.HI)
            await service.process_frame(
                STTUpdateSettingsFrame(delta=delta), FrameDirection.DOWNSTREAM
            )
            return await super().json(content_type)

    session = _UpdatedMidRequest(body=json.dumps({"channels": [{"transcript": "hello"}]}))
    service = _service(session)

    async def drop(frame, direction=None):
        pass

    service.push_frame = drop

    (first,) = [frame async for frame in service.run_stt(b"RIFF")]
    (second,) = [frame async for frame in service.run_stt(b"RIFF")]

    assert (first.language, session.requests[0][1]["language"]) == (Language.EN, "en")
    assert (second.language, session.requests[1][1]["language"]) == (Language.HI, "hi")
