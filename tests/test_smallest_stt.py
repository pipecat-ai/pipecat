#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for SmallestSTTService's Pulse 2.0 model support."""

import json
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, urlparse

import pytest
from websockets.protocol import State

from pipecat.frames.frames import (
    TranscriptionFinalizedFrame,
    TranscriptionFrame,
    TranscriptionSpeaker,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.smallest.stt import SmallestSTTModel, SmallestSTTService
from pipecat.services.stt_service import STTSettings
from pipecat.transcriptions.language import Language


def test_default_model_is_pulse():
    service = SmallestSTTService(api_key="test-key")
    assert service._settings.model == SmallestSTTModel.PULSE.value


def test_pulse_2_defaults_to_english():
    service = SmallestSTTService(
        api_key="test-key",
        settings=SmallestSTTService.Settings(model=SmallestSTTModel.PULSE_2.value),
    )
    assert service._settings.language == "en"


def test_pulse_2_accepts_regional_english_string():
    service = SmallestSTTService(
        api_key="test-key",
        settings=SmallestSTTService.Settings(
            model=SmallestSTTModel.PULSE_2.value, language="en-US"
        ),
    )
    assert service._settings.language == "en"


def test_pulse_2_rejects_non_english_language_at_construction():
    with pytest.raises(ValueError, match="English-only"):
        SmallestSTTService(
            api_key="test-key",
            settings=SmallestSTTService.Settings(
                model=SmallestSTTModel.PULSE_2.value, language=Language.HI
            ),
        )


def test_pulse_rejects_english_only_restriction_does_not_apply():
    """Non-English languages are fine on the default `pulse` model."""
    service = SmallestSTTService(
        api_key="test-key",
        settings=SmallestSTTService.Settings(language=Language.HI),
    )
    assert service._settings.language == "hi"


@pytest.mark.asyncio
async def test_switching_to_pulse_2_with_non_english_language_raises():
    service = SmallestSTTService(api_key="test-key")

    with pytest.raises(ValueError, match="English-only"):
        await service._update_settings(
            STTSettings(model=SmallestSTTModel.PULSE_2.value, language=Language.HI)
        )


@pytest.mark.asyncio
async def test_switching_to_pulse_2_with_regional_english_string_succeeds():
    service = SmallestSTTService(api_key="test-key")
    service._disconnect = AsyncMock()
    service._connect = AsyncMock()

    await service._update_settings(
        STTSettings(model=SmallestSTTModel.PULSE_2.value, language="en-US")
    )
    assert service._settings.model == SmallestSTTModel.PULSE_2.value


def test_emotion_and_gender_detection_default_on():
    service = SmallestSTTService(api_key="test-key")
    assert service._settings.emotion_detection is True
    assert service._settings.gender_detection is True


def test_eou_timeout_ms_defaults_unset():
    service = SmallestSTTService(api_key="test-key")
    assert service._settings.eou_timeout_ms is None


@pytest.mark.asyncio
async def test_eou_timeout_ms_omitted_from_url_by_default():
    service = SmallestSTTService(api_key="test-key")
    service._websocket_connect = AsyncMock()
    service._call_event_handler = AsyncMock()

    await service._connect_websocket()

    url = service._websocket_connect.call_args.args[0]
    assert "eou_timeout_ms" not in url


@pytest.mark.asyncio
async def test_eou_timeout_ms_included_in_url_when_set():
    service = SmallestSTTService(
        api_key="test-key",
        settings=SmallestSTTService.Settings(eou_timeout_ms=300),
    )
    service._websocket_connect = AsyncMock()
    service._call_event_handler = AsyncMock()

    await service._connect_websocket()

    url = service._websocket_connect.call_args.args[0]
    assert "eou_timeout_ms=300" in url


async def _connect_query(service: SmallestSTTService) -> dict[str, list[str]]:
    """Return the query the service connects with, without opening a socket."""
    urls = []

    async def fake_websocket_connect(url, **kwargs):
        urls.append(url)
        raise ConnectionError("not connecting in tests")

    service._websocket_connect = fake_websocket_connect
    service.push_error = AsyncMock()
    service._call_event_handler = AsyncMock()
    service._sample_rate = 16000
    await service._connect_websocket()
    return parse_qs(urlparse(urls[0]).query)


@pytest.mark.asyncio
async def test_diarize_requests_word_timestamps():
    service = SmallestSTTService(
        api_key="test-key",
        settings=SmallestSTTService.Settings(diarize=True, speaker_format="{speaker}: {text}"),
    )

    query = await _connect_query(service)

    assert query["diarize"] == ["true"]
    assert query["word_timestamps"] == ["true"]
    assert "speaker_format" not in query


@pytest.mark.asyncio
async def test_diarized_final_emits_one_frame_per_speaker_run():
    service = SmallestSTTService(
        api_key="test-key",
        settings=SmallestSTTService.Settings(diarize=True, speaker_format="{speaker}: {text}"),
    )
    service._user_id = "session-user"
    pushed = []

    async def fake_push_frame(frame, direction=None):
        pushed.append(frame)

    service.push_frame = fake_push_frame

    await service._process_response(
        {
            "transcript": "Hello, there. Hi.",
            "is_final": True,
            "words": [
                {"word": "Hello,", "speaker": 0},
                {"word": "there.", "speaker": 0},
                {"word": "Hi.", "speaker": 1},
            ],
        }
    )

    frames = [f for f in pushed if isinstance(f, TranscriptionFrame)]
    assert [(f.speaker, f.text) for f in frames] == [
        (TranscriptionSpeaker("0", 1), "0: Hello, there."),
        (TranscriptionSpeaker("1", 2), "1: Hi."),
    ]
    assert all(f.user_id == "session-user" for f in frames)


@pytest.mark.asyncio
async def test_speaker_format_update_does_not_reconnect():
    service = SmallestSTTService(api_key="test-key")
    service._disconnect = AsyncMock()
    service._connect = AsyncMock()

    changed = await service._update_settings(
        SmallestSTTService.Settings(speaker_format="{speaker}: {text}")
    )

    assert "speaker_format" in changed
    service._disconnect.assert_not_awaited()


# --- Finalize handshake -------------------------------------------------------
#
# On a VAD stop the service sends ``{"type": "finalize"}``. Smallest answers with
# one final marked ``from_finalize``; the transcript on it marks the utterance
# finalized, so the turn ends without waiting out the STT timeout.


class _FakeWebSocket:
    def __init__(self, fail: bool = False):
        self.state = State.OPEN
        self.fail = fail
        self.sent: list[str] = []

    async def send(self, message):
        if self.fail:
            raise ConnectionError("send failed")
        self.sent.append(message)


@pytest.fixture
def finalize_service(monkeypatch):
    """A service wired to a fake socket, plus the frames it pushes downstream."""
    pushed = []

    async def capture(self, frame, direction=FrameDirection.DOWNSTREAM):
        pushed.append(frame)

    monkeypatch.setattr(FrameProcessor, "push_frame", capture)

    service = SmallestSTTService(api_key="test-key")
    service._websocket = _FakeWebSocket()
    service._handle_transcription = AsyncMock()
    service.emit_stt_usage_metrics = AsyncMock()
    service.stop_ttfb_metrics = AsyncMock()
    service._cancel_ttfb_timeout = AsyncMock()
    service._call_event_handler = AsyncMock()
    return service, pushed


def _flush_reply(text: str = "hello there") -> dict:
    return {"transcript": text, "is_final": True, "from_finalize": True}


def _final(text: str = "hello there") -> dict:
    return {"transcript": text, "is_final": True}


async def _speak(service):
    await service.process_frame(VADUserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)


async def _pause(service):
    # stop_secs=0.0 skips the TTFB timer task, which needs a running pipeline.
    await service.process_frame(
        VADUserStoppedSpeakingFrame(stop_secs=0.0), FrameDirection.DOWNSTREAM
    )


def _finalized(pushed) -> list[bool]:
    return [f.finalized for f in pushed if isinstance(f, TranscriptionFrame)]


@pytest.mark.asyncio
async def test_finalize_reply_with_text_is_finalized(finalize_service):
    service, pushed = finalize_service
    await _speak(service)
    await _pause(service)
    assert [json.loads(m) for m in service._websocket.sent] == [{"type": "finalize"}]

    await service._process_response(_flush_reply())

    assert _finalized(pushed) == [True]


@pytest.mark.asyncio
async def test_ordinary_final_is_not_finalized(finalize_service):
    service, pushed = finalize_service
    await _speak(service)
    await service._process_response(_final())
    await _pause(service)
    # A final without ``from_finalize`` (the service's own endpointing) never closes the turn.
    await service._process_response(_final())

    assert _finalized(pushed) == [False, False]


@pytest.mark.asyncio
async def test_empty_finalize_reply_finalizes_the_transcript_already_pushed(finalize_service):
    service, pushed = finalize_service
    await _speak(service)
    await service._process_response(_final())
    await _pause(service)
    await service._process_response(_flush_reply(""))

    assert _finalized(pushed) == [False]
    assert isinstance(pushed[-1], TranscriptionFinalizedFrame)


@pytest.mark.asyncio
async def test_null_transcript_does_not_raise(finalize_service):
    service, pushed = finalize_service
    await _speak(service)
    await _pause(service)

    await service._process_response({"transcript": None, "is_final": True, "from_finalize": True})

    assert isinstance(pushed[-1], TranscriptionFinalizedFrame)


@pytest.mark.asyncio
async def test_reply_after_the_user_resumes_is_not_finalized(finalize_service):
    service, pushed = finalize_service
    await _speak(service)
    await _pause(service)
    await _speak(service)  # the user resumes before the reply
    await service._process_response(_flush_reply("first part"))

    assert _finalized(pushed) == [False]
    assert not any(isinstance(f, TranscriptionFinalizedFrame) for f in pushed)


@pytest.mark.asyncio
async def test_only_the_reply_to_the_newest_finalize_is_finalized(finalize_service):
    service, pushed = finalize_service
    await _speak(service)
    await _pause(service)  # finalize 1
    await _speak(service)
    await _pause(service)  # finalize 2
    await service._process_response(_flush_reply("first part"))
    await service._process_response(_flush_reply("second part"))

    assert _finalized(pushed) == [False, True]


@pytest.mark.asyncio
async def test_reply_processed_while_send_is_suspended_is_finalized(finalize_service):
    service, pushed = finalize_service
    socket = service._websocket

    async def send_then_reply(message):
        socket.sent.append(message)
        await service._process_response(_flush_reply())

    socket.send = send_then_reply
    await _speak(service)
    await _pause(service)

    assert _finalized(pushed) == [True]
    assert service._finalize_inflight == 0


@pytest.mark.asyncio
async def test_failed_finalize_send_leaves_no_state(finalize_service):
    service, pushed = finalize_service
    service._websocket = _FakeWebSocket(fail=True)
    await _speak(service)
    await _pause(service)

    assert service._finalize_inflight == 0
    await service._process_response(_final("late text"))
    assert _finalized(pushed) == [False]


@pytest.mark.asyncio
async def test_disconnect_forgets_unanswered_finalizes(finalize_service):
    service, pushed = finalize_service
    await _speak(service)
    await _pause(service)
    await service._disconnect_websocket()

    assert service._finalize_inflight == 0
    await service._process_response(_flush_reply())  # a reply from the old connection
    assert _finalized(pushed) == [False]
