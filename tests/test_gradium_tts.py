#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Gradium TTS services against a fake Gradium server."""

import asyncio
import base64
import json
import re
from unittest.mock import AsyncMock

import pytest
from loguru import logger
from websockets.protocol import State

from pipecat.frames.frames import (
    AggregatedTextFrame,
    Frame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TextType,
    TranscriptionSpeaker,
    TTSAudioRawFrame,
    TTSMetadataFrame,
    TTSSpeakFrame,
    TTSTextFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.pipeline.worker import PipelineParams
from pipecat.services.gradium.tts import (
    GradiumMultiSpeakerTTSService,
    GradiumTTSService,
)
from pipecat.services.gradium.tts.common import _GradiumRequest
from pipecat.services.tts_service import TextAggregationMode, TTSContext
from pipecat.tests.utils import run_test
from pipecat.utils.text.speakers import SPEAKER_TAG, speaker_tag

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
            reply = (msg["text"], msg.get("speaker_id", 0))
            if self._buffer_until_eos:
                self._pending_text.setdefault(req, []).append(reply)
            else:
                self._reply_to_text(req, *reply)
        elif msg["type"] == "end_of_stream":
            for reply in self._pending_text.pop(req, []):
                self._reply_to_text(req, *reply)
            self._replies.put_nowait({"type": "end_of_stream", "client_req_id": req})

    def _reply_to_text(self, req: str, text: str, speaker: int):
        """Reply as Gradium does: a word at a time, emotion tags unspoken, a
        backchannel as the other speaker's word, then the text's audio."""
        for token in re.findall(r"<[^>]*>|\[\[.*?\]\]|\[[^\[\]]*\]|[^\s\[<]+", text):
            if token.startswith("<"):
                continue
            if token.startswith("[["):
                word, stream = token[2:-2], 1 - speaker
            elif token.startswith("[") and token != "[laughter]":
                continue
            else:
                word, stream = token, speaker
            self._replies.put_nowait(
                {
                    "type": "text",
                    "text": word,
                    "start_s": 0.0,
                    "stream_id": stream,
                    "client_req_id": req,
                }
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


async def _speak(
    service, frames: list[Frame], pipeline_params: PipelineParams | None = None
) -> _FakeGradium:
    """Run ``frames`` through ``service`` connected to a fake server; the server."""
    server = _FakeGradium()
    service._websocket_connect = AsyncMock(return_value=server)
    await run_test(service, frames_to_send=frames, pipeline_params=pipeline_params)
    return server


def _tag(number: int) -> str:
    """The tag of a speaker, by number: 1 for the first."""
    return speaker_tag(number - 1)


def _part(service, text: str, number: int, context_id: str = "ctx") -> list[dict]:
    """Build the messages for one speaker's part, as ``run_tts`` does."""
    speaker = TranscriptionSpeaker(label=f"Speaker {number}", number=number)
    service._tts_contexts.setdefault(context_id, TTSContext()).speaker = speaker
    return service._build_text_msgs(text, context_id)


def _reply(*texts: str) -> list[Frame]:
    """An LLM response made of ``texts``."""
    return [LLMFullResponseStartFrame(), *map(LLMTextFrame, texts), LLMFullResponseEndFrame()]


@pytest.mark.asyncio
async def test_multi_setup_names_every_voice_and_asks_for_one_mixed_stream():
    """The server is asked for one voice per speaker, and for the speakers
    mixed into the single mono stream the pipeline plays."""
    service = GradiumMultiSpeakerTTSService(
        api_key="key",
        json_config='{"temp": 0.5, "separate_output_streams": true}',
        settings=GradiumMultiSpeakerTTSService.Settings(voices=["a", "b", "c"]),
    )

    server = await _speak(service, [TTSSpeakFrame("Hello.")])

    [setup] = server.of_type("setup")
    assert setup["model_name"] == "tts-multistream"
    assert setup["voice_id"] == "a"
    assert setup["additional_voice_ids"] == ["b", "c"]
    assert setup["json_config"] == {
        "temp": 0.5,
        "separate_output_streams": False,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("service_class", [GradiumTTSService, GradiumMultiSpeakerTTSService])
async def test_model_settings_are_sent_in_json_config(service_class):
    """Model settings that are set go in ``json_config``, over the same keys
    passed as ``json_config``, and settings left unset are not sent."""
    service = service_class(
        api_key="key",
        json_config={"temp": 0.9, "extra_key": 1},
        settings=service_class.Settings(temp=0.3, rewrite_rules="none"),
    )

    server = await _speak(service, [TTSSpeakFrame("Hello.")])

    [setup] = server.of_type("setup")
    model_settings = {
        k: v for k, v in setup["json_config"].items() if not k.startswith("separate_")
    }
    assert model_settings == {"temp": 0.3, "rewrite_rules": "none", "extra_key": 1}


@pytest.mark.asyncio
async def test_multi_model_setting_update_applies_to_the_next_request(warnings):
    """A model setting changed at runtime is sent with the next request, and
    isn't reported as unsupported."""
    service = GradiumMultiSpeakerTTSService(api_key="key")

    await service._update_settings(GradiumMultiSpeakerTTSService.Settings(turn_gap=12))

    assert service._build_setup_msg("ctx")["json_config"]["turn_gap"] == 12
    assert not any("not currently supported" in w for w in warnings)


@pytest.mark.asyncio
async def test_multi_tags_pick_the_speaker_of_the_text_that_follows():
    """Each speaker tag starts a message for that speaker, the speaker carries
    over between sentences, and the whole response is one request, so the
    model voices the speakers together."""
    service = GradiumMultiSpeakerTTSService(api_key="key")

    server = await _speak(
        service,
        _reply(
            f"Before any tag. {_tag(2)}Welcome to the show.", f" Glad you're here.{_tag(1)}Thanks!"
        ),
    )

    texts = server.of_type("text")
    assert [(m["text"], m["speaker_id"]) for m in texts] == [
        ("Before any tag.", 0),
        ("Welcome to the show.", 1),
        ("Glad you're here.", 1),
        ("Thanks!", 0),
    ]
    assert len({m["client_req_id"] for m in texts}) == 1


@pytest.mark.asyncio
async def test_multi_reports_words_as_sent_and_reactions_apart():
    """A reaction is sent as Gradium's backchannel; clients are shown the text
    without the speaker tags or the reaction, each word with its speaker, and
    the reaction as text of its own type, with the speaker who says it."""
    service = GradiumMultiSpeakerTTSService(api_key="key")
    server = _FakeGradium()
    service._websocket_connect = AsyncMock(return_value=server)

    downstream, _ = await run_test(
        service,
        frames_to_send=_reply(
            f"{_tag(1)}I tried the robot barista,[[react: oh no]] twice.{_tag(2)}Brave."
        ),
        pipeline_params=PipelineParams(enable_expressive_conversation=True),
    )

    assert [m["text"] for m in server.of_type("text")] == [
        "[none] I tried the robot barista, [[oh no]] twice.",
        "[none] Brave.",
    ]
    sentences = [f.text for f in downstream if type(f) is AggregatedTextFrame]
    assert sentences == ["I tried the robot barista, twice.", "Brave."]
    text_frames = [f for f in downstream if isinstance(f, TTSTextFrame)]
    words = [(f.text, f.speaker.label) for f in text_frames if f.text_type == TextType.WORD]
    assert words == [
        ("I", "Speaker 1"),
        ("tried", "Speaker 1"),
        ("the", "Speaker 1"),
        ("robot", "Speaker 1"),
        ("barista,", "Speaker 1"),
        ("twice.", "Speaker 1"),
        ("Brave.", "Speaker 2"),
    ]
    context_text = " ".join(f.raw_text for f in text_frames if f.append_to_context)
    assert context_text == "I tried the robot barista,[[react: oh no]] twice. Brave."
    [backchannel] = [f for f in text_frames if f.text_type == TextType.BACKCHANNEL]
    assert (backchannel.text, backchannel.speaker.label) == ("oh no", "Speaker 2")
    assert not backchannel.append_to_context


@pytest.mark.asyncio
async def test_multi_formats_expression_tags_in_gradium_markup():
    """With expressive conversation on, the universal tags are sent in Gradium's
    markup, the delivery written again for a new speaker, who starts neutral;
    the context keeps them as the LLM wrote them."""
    service = GradiumMultiSpeakerTTSService(api_key="key")
    server = _FakeGradium()
    service._websocket_connect = AsyncMock(return_value=server)

    downstream, _ = await run_test(
        service,
        frames_to_send=_reply(
            f"{_tag(1)}<<amused>> I tried it [[laugh]] ^^twice^^.",
            f"{_tag(2)}Brave, <<neutral>> really.",
        ),
        pipeline_params=PipelineParams(enable_expressive_conversation=True),
    )

    assert [(m["text"], m["speaker_id"]) for m in server.of_type("text")] == [
        ("[amused] I tried it [laughter] **twice**.", 0),
        ("[amused] Brave, [none] really.", 1),
    ]
    text_frames = [f for f in downstream if isinstance(f, TTSTextFrame)]
    context_text = " ".join(f.raw_text for f in text_frames if f.append_to_context)
    assert context_text == "<<amused>> I tried it [[laugh]] ^^twice^^. Brave, <<neutral>> really."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text, sent",
    [
        ("Wait [[pause 300]] ^^what^^?", '[none] Wait <break time="0.3s"/> **what**?'),
        ("Wait [[pause 300]] [[laugh]] okay.", '[none] Wait <break time="0.3s"/> [laughter] okay.'),
    ],
)
async def test_multi_tracks_the_word_after_markup_after_a_pause(text, sent):
    """Markup after a pause goes with the word after it: the word reaches
    clients on time, and the context keeps the LLM's text whole."""
    service = GradiumMultiSpeakerTTSService(api_key="key")
    server = _FakeGradium()
    service._websocket_connect = AsyncMock(return_value=server)

    downstream, _ = await run_test(
        service,
        frames_to_send=_reply(f"{_tag(1)}{text}"),
        pipeline_params=PipelineParams(enable_expressive_conversation=True),
    )

    assert server.of_type("text")[0]["text"] == sent
    words = [f for f in downstream if isinstance(f, TTSTextFrame) and f.append_to_context]
    assert words[-1].text == text.split()[-1].replace("^^", "")
    assert " ".join(f.raw_text for f in words) == text


@pytest.mark.asyncio
async def test_multi_tracks_every_word_around_reactions_in_expressive_conversation():
    """A reaction where a sentence starts, after the delivery the sentence
    states, or alone at the end of a line, leaves word tracking in step: every
    spoken word reaches clients, and the context keeps the LLM's text."""
    service = GradiumMultiSpeakerTTSService(api_key="key")
    service._websocket_connect = AsyncMock(return_value=_FakeGradium())
    text = (
        f"{_tag(1)}Fans are passionate, like in Latin America.[[react: Definitely]] Stadiums "
        f"get loud.{_tag(2)}Did you know that?[[react: Really?]]{_tag(1)}Yeah, more than "
        "the Olympics."
    )

    downstream, _ = await run_test(
        service,
        frames_to_send=_reply(text),
        pipeline_params=PipelineParams(enable_expressive_conversation=True),
    )

    text_frames = [f for f in downstream if isinstance(f, TTSTextFrame)]
    words = [f.text for f in text_frames if f.text_type == TextType.WORD if f.text]
    assert " ".join(words) == (
        "Fans are passionate, like in Latin America. Stadiums get loud. "
        "Did you know that? Yeah, more than the Olympics."
    )
    reactions = [f.text for f in text_frames if f.text_type == TextType.BACKCHANNEL]
    assert reactions == ["Definitely", "Really?"]
    context_text = "".join(f.raw_text for f in text_frames if f.append_to_context)
    assert context_text.replace(" ", "") == SPEAKER_TAG.sub("", text).replace(" ", "")


@pytest.mark.asyncio
async def test_multi_out_of_range_speaker_and_leading_backchannel():
    """A tag for a speaker with no voice falls back to the first, and a backchannel
    that would open a turn, which fails the session, is dropped."""
    service = GradiumMultiSpeakerTTSService(api_key="key")

    server = await _speak(service, _reply(f"{speaker_tag(5)}Who? {_tag(2)}[[yeah]] Me."))

    assert [(m["text"], m["speaker_id"]) for m in server.of_type("text")] == [
        ("Who?", 0),
        ("Me.", 1),
    ]


def test_multi_keeps_a_backchannel_that_opens_a_message_within_a_turn():
    """A sentence that opens with a backchannel, in the middle of a speaker's
    turn, keeps it; only one that opens a turn is dropped."""
    service = GradiumMultiSpeakerTTSService(api_key="key")
    service._requests["ctx"] = _GradiumRequest(voices=2)

    first = _part(service, "I never told it my name.", 2)
    second = _part(service, "[[wait what]] I paid with my card.", 2)
    third = _part(service, "[[no way]] Really?", 1)

    assert [(m["text"], m["speaker_id"]) for m in first + second + third] == [
        ("I never told it my name.", 1),
        ("[[wait what]] I paid with my card.", 1),
        ("Really?", 0),
    ]


class _FailingGradium(_FakeGradium):
    """A Gradium server that answers the first text with an error, and nothing more."""

    async def send(self, raw: str):
        msg = json.loads(raw)
        self.sent.append(msg)
        if msg["type"] == "text":
            self._replies.put_nowait(
                {"type": "error", "message": "bad markup", "client_req_id": msg["client_req_id"]}
            )


@pytest.mark.asyncio
async def test_server_error_ends_the_request():
    service = GradiumMultiSpeakerTTSService(api_key="key")
    server = _FailingGradium()
    service._websocket_connect = AsyncMock(return_value=server)
    ended: list[str] = []
    original = service.remove_audio_context

    async def remove_audio_context(context_id):
        ended.append(context_id)
        await original(context_id)

    service.remove_audio_context = remove_audio_context

    await run_test(service, frames_to_send=[TTSSpeakFrame(f"{_tag(1)}Hello there.")])

    request_id = server.of_type("setup")[0]["client_req_id"]
    assert ended == [request_id]
    assert request_id not in service._requests


@pytest.mark.parametrize(
    "text, sent",
    [
        ("Ha [laughter:2] good one.", "Ha [laughter] good one."),
        ("I lost it,[[oh no]] [[really]] twice.", "I lost it,[[oh no]] twice."),
        ("I lost it,[[[amused] ha]] twice.", "I lost it, twice."),
        ("Well [amused:2] fine.", "Well [amused:2] fine."),
        ("Let me see,[[[checking calendar]]] Tuesday.", "Let me see, Tuesday."),
    ],
)
def test_multi_cleans_up_markup_gradium_rejects(text, sent):
    service = GradiumMultiSpeakerTTSService(api_key="key")
    service._requests["ctx"] = _GradiumRequest(voices=2)

    msgs = service._build_text_msgs(text, "ctx")

    assert [m["text"] for m in msgs] == [sent]


@pytest.mark.asyncio
async def test_multi_drops_a_stage_direction_in_brackets():
    """Text the LLM made up in three brackets, which fails the session, isn't
    sent, no stray bracket of it either; one in single brackets is sent as the
    tag it reads as, which Gradium ignores."""
    service = GradiumMultiSpeakerTTSService(api_key="key")

    server = await _speak(
        service,
        _reply(
            f"{_tag(1)}Let me see,[[[checking calendar]]] Tuesday.",
            f"{_tag(2)}Okay, [checking calendar] fine.",
        ),
    )

    assert [m["text"] for m in server.of_type("text")] == [
        "Let me see, Tuesday.",
        "Okay, [checking calendar] fine.",
    ]


@pytest.mark.asyncio
async def test_multi_keeps_a_reaction_with_sentence_punctuation_whole():
    service = GradiumMultiSpeakerTTSService(api_key="key")

    server = await _speak(
        service,
        _reply(f"{_tag(2)}Sure,[[react: oh! really?]] fine."),
        PipelineParams(enable_expressive_conversation=True),
    )

    assert [m["text"] for m in server.of_type("text")] == ["[none] Sure, [[oh! really?]] fine."]


@pytest.mark.asyncio
async def test_multi_reports_a_backchannel_heard_a_word_early():
    """The server can report a backchannel before the word it follows: it still
    reaches clients, once, and the words of the line all match."""
    service = GradiumMultiSpeakerTTSService(api_key="key")
    service._requests["ctx"] = _GradiumRequest(voices=2)
    _part(service, "I never told it my name.", 2)
    _part(service, "[[wait what]] I paid.", 2)
    words: list[str] = []
    backchannels: list[str] = []

    async def add_word_timestamps(word_times, context_id):
        words.extend(word for word, _ in word_times)

    async def append_to_audio_context(context_id, frame):
        backchannels.append(frame.text)

    service.add_word_timestamps = add_word_timestamps
    service.append_to_audio_context = append_to_audio_context

    replies = [(1, "I"), (1, "never"), (1, "told"), (1, "it"), (1, "my"), (0, "wait what")]
    replies += [(1, "name."), (1, "I"), (1, "paid.")]
    for stream, text in replies:
        await service._report_word({"text": text, "stream_id": stream, "start_s": 0.0}, "ctx")

    assert words == ["I", "never", "told", "it", "my", "name.", "I", "paid."]
    assert backchannels == ["wait what"]
    assert not service._requests["ctx"].expected


@pytest.mark.asyncio
async def test_multi_tells_a_backchannel_from_the_next_speakers_word_by_its_words():
    """A reaction at the end of a line, behind the delivery its sentence
    states, heard a word early as Gradium reports it: the next speaker's first
    word is still matched as a word, not taken for the backchannel."""
    service = GradiumMultiSpeakerTTSService(api_key="key")
    service._requests["ctx"] = _GradiumRequest(voices=2)
    _part(service, "Did you know that?", 2)
    _part(service, "<[none]> <[[Really?]]>", 2)
    _part(service, "Yeah, even more.", 1)
    words: list[str] = []
    backchannels: list[str] = []

    async def add_word_timestamps(word_times, context_id):
        words.extend(word for word, _ in word_times)

    async def append_to_audio_context(context_id, frame):
        backchannels.append(frame.text)

    service.add_word_timestamps = add_word_timestamps
    service.append_to_audio_context = append_to_audio_context

    # The order Gradium reported a reaction at the end of a line in.
    replies = [(1, "Did"), (1, "you"), (1, "know"), (0, "Really?"), (1, "that?")]
    replies += [(0, "Yeah,"), (0, "even"), (0, "more.")]
    for stream, text in replies:
        await service._report_word({"text": text, "stream_id": stream, "start_s": 0.0}, "ctx")

    assert words == ["Did", "you", "know", "that?", "Yeah,", "even", "more."]
    assert backchannels == ["Really?"]
    assert not service._requests["ctx"].expected


def test_multi_requires_sentence_aggregation():
    with pytest.raises(ValueError, match="sentence text aggregation"):
        GradiumMultiSpeakerTTSService(
            api_key="key", text_aggregation_mode=TextAggregationMode.TOKEN
        )


def test_multi_rejects_an_empty_voice_list():
    with pytest.raises(ValueError, match="at least one voice"):
        GradiumMultiSpeakerTTSService(
            api_key="key", settings=GradiumMultiSpeakerTTSService.Settings(voices=[])
        )


@pytest.mark.asyncio
async def test_multi_voices_update_waits_for_the_next_request():
    """A new voice list applies from the next request."""
    service = GradiumMultiSpeakerTTSService(
        api_key="key", settings=GradiumMultiSpeakerTTSService.Settings(voices=["first", "second"])
    )
    server = _FakeGradium(buffer_until_eos=True)
    service._websocket_connect = AsyncMock(return_value=server)

    await run_test(
        service,
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame(f"{_tag(1)}Welcome to the show."),
            LLMTextFrame(f" {_tag(2)}Thanks."),
            LLMFullResponseEndFrame(),
            TTSUpdateSettingsFrame(delta=service.Settings(voices=["a", "b", "c"])),
            TTSSpeakFrame(f"{_tag(3)}Hello."),
        ],
    )

    first, second = server.of_type("setup")
    assert first["additional_voice_ids"] == ["second"]
    assert second["additional_voice_ids"] == ["b", "c"]
    assert [m["speaker_id"] for m in server.of_type("text")] == [0, 1, 2]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "voices, speakers",
    [(["a", "b", "c"], ["Ana", "Bo", "Speaker 3"]), (["a"], None)],
)
async def test_multi_voices_update_tells_the_llm_the_new_speakers(voices, speakers):
    """A new voice list changes the speakers, and the LLM is told, even of none."""
    service = GradiumMultiSpeakerTTSService(
        api_key="key",
        speaker_names=["Ana", "Bo"],
        settings=GradiumMultiSpeakerTTSService.Settings(voices=["first", "second"]),
    )
    service._websocket_connect = AsyncMock(return_value=_FakeGradium())

    _, upstream = await run_test(
        service,
        frames_to_send=[TTSUpdateSettingsFrame(delta=service.Settings(voices=voices))],
    )

    broadcast = [f.speakers for f in upstream if isinstance(f, TTSMetadataFrame)]
    assert broadcast == [["Ana", "Bo"], speakers]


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


def test_multi_speaker_range_follows_the_voices_the_request_opened_with():
    """A speaker is checked against the request's own voices, so a voice list
    changed mid-request can't send a speaker the request has no voice for."""
    service = GradiumMultiSpeakerTTSService(
        api_key="key", settings=GradiumMultiSpeakerTTSService.Settings(voices=["a", "b", "c"])
    )
    service._requests["ctx"] = _GradiumRequest(voices=2)

    msgs = _part(service, "Hi.", 3)

    assert [m["speaker_id"] for m in msgs] == [0]


def test_multi_declares_a_speaker_for_each_voice():
    """The service's speakers are its speaker names, one for each voice, so
    the LLM is taught to tag its lines with them."""
    named = GradiumMultiSpeakerTTSService(api_key="key", speaker_names=["Harper", "Nolan"])
    unnamed = GradiumMultiSpeakerTTSService(api_key="key")
    one_voice = GradiumMultiSpeakerTTSService(
        api_key="key", settings=GradiumMultiSpeakerTTSService.Settings(voices=["a"])
    )

    assert named.speakers == ["Harper", "Nolan"]
    assert unnamed.speakers == ["Speaker 1", "Speaker 2"]
    assert one_voice.speakers is None
    # With one voice, no other speaker can react.
    assert named.get_expression_adapter().capabilities().reactions
    assert not one_voice.get_expression_adapter().capabilities().reactions
    assert named.service_metadata_frame().speakers == ["Harper", "Nolan"]
