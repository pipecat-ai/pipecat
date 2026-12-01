#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Gradium TTS services against a fake Gradium server."""

import asyncio
import base64
import json
from unittest.mock import AsyncMock

import pytest
from loguru import logger
from websockets.protocol import State

from pipecat.frames.frames import (
    Frame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.services.gradium.tts import (
    GradiumMultiTTSService,
    GradiumTTSJsonConfig,
    GradiumTTSService,
)
from pipecat.tests.utils import run_test

#: 80 ms of 48 kHz silence, as the server sends audio.
_AUDIO = base64.b64encode(b"\x00" * 7680).decode()


class _FakeGradium:
    """A Gradium TTS websocket: records what it is sent, and answers like the server.

    Each ``text`` is answered with a word and an audio chunk for its request,
    and each ``end_of_stream`` with the request's own ``end_of_stream``.
    """

    def __init__(self, *, buffer_until_eos: bool = False):
        self.state = State.OPEN
        self.sent: list[dict] = []
        self._replies: asyncio.Queue[dict | None] = asyncio.Queue()
        self._buffer_until_eos = buffer_until_eos
        self._pending_text: dict[str, list[str]] = {}

    async def send(self, raw: str):
        msg = json.loads(raw)
        self.sent.append(msg)
        req = msg.get("client_req_id")
        if msg["type"] == "text":
            if self._buffer_until_eos:
                self._pending_text.setdefault(req, []).append(msg["text"])
            else:
                self._reply_to_text(req, msg["text"])
        elif msg["type"] == "end_of_stream":
            for text in self._pending_text.pop(req, []):
                self._reply_to_text(req, text)
            self._replies.put_nowait({"type": "end_of_stream", "client_req_id": req})

    def _reply_to_text(self, req: str, text: str):
        self._replies.put_nowait(
            {"type": "text", "text": text, "start_s": 0.0, "client_req_id": req}
        )
        self._replies.put_nowait({"type": "audio", "audio": _AUDIO, "client_req_id": req})

    async def close(self):
        self.state = State.CLOSED
        self._replies.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        reply = await self._replies.get()
        if reply is None:
            raise StopAsyncIteration
        return json.dumps(reply)

    def of_type(self, kind: str) -> list[dict]:
        return [m for m in self.sent if m["type"] == kind]


async def _speak(service, frames: list[Frame]) -> _FakeGradium:
    """Run ``frames`` through ``service`` connected to a fake server; the server."""
    server = _FakeGradium()
    service._websocket_connect = AsyncMock(return_value=server)
    await run_test(service, frames_to_send=frames)
    return server


def _reply(*texts: str) -> list[Frame]:
    """An LLM response made of ``texts``."""
    return [LLMFullResponseStartFrame(), *map(LLMTextFrame, texts), LLMFullResponseEndFrame()]


def _speaker(speaker: int) -> TTSUpdateSettingsFrame:
    return TTSUpdateSettingsFrame(delta=GradiumMultiTTSService.Settings(speaker=speaker))


@pytest.mark.asyncio
async def test_multi_setup_names_every_voice_and_asks_for_one_mixed_stream():
    """The server is asked for one voice per speaker, a text stream per speaker
    and the speakers mixed into the single mono stream the pipeline plays."""
    service = GradiumMultiTTSService(
        api_key="key",
        json_config='{"temp": 0.5, "separate_output_streams": true}',
        settings=GradiumMultiTTSService.Settings(voices=["a", "b", "c"]),
    )

    server = await _speak(service, [TTSSpeakFrame("Hello.")])

    [setup] = server.of_type("setup")
    assert setup["model_name"] == "tts-multistream"
    assert setup["voice_id"] == "a"
    assert setup["additional_voice_ids"] == ["b", "c"]
    assert setup["json_config"] == {
        "temp": 0.5,
        "separate_input_streams": True,
        "separate_output_streams": False,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("service_class", [GradiumTTSService, GradiumMultiTTSService])
@pytest.mark.parametrize(
    "json_config",
    [
        GradiumTTSJsonConfig(temp=0.3, rewrite_rules="none"),
        {"temp": 0.3, "rewrite_rules": "none"},
    ],
    ids=["dataclass", "dict"],
)
async def test_json_config_sends_only_the_fields_that_are_set(service_class, json_config):
    """The model settings are sent as given, a ``JsonConfig`` leaving out the
    fields that are not set, so the server applies its own defaults to them."""
    service = service_class(api_key="key", json_config=json_config)

    server = await _speak(service, [TTSSpeakFrame("Hello.")])

    [setup] = server.of_type("setup")
    model_settings = {
        k: v for k, v in setup["json_config"].items() if not k.startswith("separate_")
    }
    assert model_settings == {"temp": 0.3, "rewrite_rules": "none"}


@pytest.mark.asyncio
async def test_multi_text_goes_to_the_speaker_current_when_it_was_received():
    """A speaker change applies to the text after it: text the service was still
    aggregating when the change arrived stays with the earlier speaker, and both
    speakers share the response's request, so the model voices them together."""
    service = GradiumMultiTTSService(api_key="key")

    server = await _speak(
        service,
        [
            LLMFullResponseStartFrame(),
            LLMTextFrame("Welcome to the show. And our"),
            _speaker(1),
            LLMTextFrame("Thanks for having me."),
            LLMFullResponseEndFrame(),
        ],
    )

    texts = server.of_type("text")
    assert [(m["text"].strip(), m["speaker_id"]) for m in texts] == [
        ("Welcome to the show.", 0),
        ("And our", 0),
        ("Thanks for having me.", 1),
    ]
    assert len({m["client_req_id"] for m in texts}) == 1


@pytest.mark.asyncio
async def test_multi_voice_and_speaker_update_waits_for_the_next_request():
    """Keep the original voices and audio until the current request finishes."""
    service = GradiumMultiTTSService(
        api_key="key", settings=GradiumMultiTTSService.Settings(voices=["first", "second"])
    )
    server = _FakeGradium(buffer_until_eos=True)
    connect = AsyncMock(return_value=server)
    service._websocket_connect = connect

    downstream, _ = await run_test(
        service,
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("Welcome to the show"),
            TTSUpdateSettingsFrame(
                delta=service.Settings(voices=["new-first", "new-second", "new-third"], speaker=2)
            ),
            LLMTextFrame("Today's topic is music."),
            LLMFullResponseEndFrame(),
            TTSSpeakFrame("Let's hear from our guest."),
        ],
    )

    connect.assert_awaited_once()
    first, second = server.of_type("setup")
    first_id, second_id = first["client_req_id"], second["client_req_id"]
    assert (first["voice_id"], first["additional_voice_ids"]) == ("first", ["second"])
    assert (second["voice_id"], second["additional_voice_ids"]) == (
        "new-first",
        ["new-second", "new-third"],
    )
    assert [(m["client_req_id"], m["speaker_id"]) for m in server.of_type("text")] == [
        (first_id, 0),
        (first_id, 0),
        (second_id, 2),
    ]
    assert [f.context_id for f in downstream if isinstance(f, TTSAudioRawFrame)] == [
        first_id,
        first_id,
        second_id,
    ]


@pytest.mark.asyncio
async def test_multi_refuses_a_speaker_without_a_voice():
    """A speaker update with no voice to speak with is refused whole, and the
    service keeps speaking with the settings it had."""
    service = GradiumMultiTTSService(
        api_key="key", settings=GradiumMultiTTSService.Settings(speaker=1)
    )
    service.push_error = AsyncMock()

    changed = await service._update_settings(
        GradiumMultiTTSService.Settings(voices=["a", "b", "c"], speaker=3)
    )

    assert changed == {}
    service.push_error.assert_awaited_once()
    assert service._build_text_msg("Hi.", "ctx")["speaker_id"] == 1
    assert service._build_setup_msg("ctx")["additional_voice_ids"] == ["4SZHfMpw-p46Ywgs"]


def test_multi_rejects_settings_without_a_voice_for_the_speaker():
    """A service whose speaker has no voice fails at construction, not on first text."""
    with pytest.raises(ValueError, match="out of range"):
        GradiumMultiTTSService(api_key="key", settings=GradiumMultiTTSService.Settings(speaker=2))


@pytest.mark.asyncio
async def test_single_setup_asks_for_the_configured_model_and_voice():
    """The model and voice settings both reach the server."""
    service = GradiumTTSService(
        api_key="key", settings=GradiumTTSService.Settings(model="m-1", voice="v-1")
    )

    server = await _speak(service, _reply("Hello there."))

    [setup] = server.of_type("setup")
    assert (setup["model_name"], setup["voice_id"]) == ("m-1", "v-1")
    assert "speaker_id" not in server.of_type("text")[0]


@pytest.mark.asyncio
async def test_single_model_update_waits_for_the_next_request():
    """A model change leaves the current request on the original connection."""
    service = GradiumTTSService(api_key="key")
    server = _FakeGradium(buffer_until_eos=True)
    connect = AsyncMock(return_value=server)
    service._websocket_connect = connect

    downstream, _ = await run_test(
        service,
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("This is the first sentence. This is"),
            TTSUpdateSettingsFrame(delta=service.Settings(model="other-model")),
            LLMTextFrame(" the second sentence."),
            LLMFullResponseEndFrame(),
            TTSSpeakFrame("This is the next request."),
        ],
    )

    connect.assert_awaited_once()
    first, second = server.of_type("setup")
    assert (first["model_name"], second["model_name"]) == ("default", "other-model")
    assert [f.context_id for f in downstream if isinstance(f, TTSAudioRawFrame)] == [
        first["client_req_id"],
        first["client_req_id"],
        second["client_req_id"],
    ]


@pytest.fixture
def warnings():
    """The warning messages logged during the test."""
    records: list[str] = []
    sink = logger.add(lambda m: records.append(m.record["message"]), level="WARNING")
    yield records
    logger.remove(sink)


def test_single_setup_selects_the_default_model():
    service = GradiumTTSService(api_key="key")

    assert service._build_setup_msg("ctx")["model_name"] == "default"


@pytest.mark.asyncio
async def test_single_model_update_is_not_reported_as_unsupported(warnings):
    service = GradiumTTSService(api_key="key")

    await service._update_settings(GradiumTTSService.Settings(model="other-model"))

    assert service._build_setup_msg("ctx")["model_name"] == "other-model"
    assert not any("not currently supported" in w for w in warnings)
