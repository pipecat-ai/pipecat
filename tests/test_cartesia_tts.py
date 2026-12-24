#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import base64
import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from websockets.protocol import State

from pipecat.adapters.tts.services.cartesia_adapter import (
    CartesiaExpressionAdapter,
)
from pipecat.expressive.expression import DeliveryScope
from pipecat.frames.frames import (
    AggregatedTextFrame,
    AggregatedTextProgressFrame,
    ErrorFrame,
    Frame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.pipeline.worker import PipelineParams
from pipecat.services.cartesia.tts import (
    CartesiaHttpTTSService,
    CartesiaTTSService,
    GenerationConfig,
    language_to_cartesia_language,
)
from pipecat.services.tts_service import TextAggregationMode
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language
from pipecat.utils.string import TextPartForConcatenation, concatenate_aggregated_text

# 20 ms of 24 kHz silence, sent for every transcript.
AUDIO = b"\x00\x00" * 480


def _timestamps(
    words: list[str], starts: list[float] | None = None, ends: list[float] | None = None
) -> dict:
    """A ``word_timestamps`` payload; every word starts at 0 unless given."""
    stamps: dict = {"words": words, "start": starts or [0.0] * len(words)}
    if ends is not None:
        stamps["end"] = ends
    return stamps


class FakeCartesiaWebsocket:
    """A Cartesia connection that answers like the server.

    Each transcript gets a chunk of audio. The n-th context flush (an empty
    transcript with ``continue`` off) gets the n-th list of timestamp payloads
    in ``flushes``, then ``done``.
    """

    def __init__(
        self,
        requests: list[dict],
        flushes: list[list[dict]],
        connection_error: dict | None = None,
        stale_error: dict | None = None,
        current_context_error: bool = False,
    ):
        self.state = State.OPEN
        self._requests = requests
        self._flushes = flushes
        self._connection_error = connection_error
        self._stale_error = stale_error
        self._current_context_error = current_context_error
        self._incoming: asyncio.Queue[str] = asyncio.Queue()

    def _feed(self, message: dict):
        self._incoming.put_nowait(json.dumps(message))

    async def send(self, data: str):
        message = json.loads(data)
        self._requests.append(message)
        context_id = message["context_id"]
        if message.get("transcript"):
            if self._connection_error is not None:
                self._feed(self._connection_error)
                return
            if self._current_context_error:
                self._feed({"type": "error", "context_id": context_id, "error": "context failed"})
                return
            if self._stale_error is not None:
                self._feed(self._stale_error)
            audio = base64.b64encode(AUDIO).decode()
            self._feed({"type": "chunk", "context_id": context_id, "data": audio})
        elif message.get("continue") is False:
            for stamps in self._flushes.pop(0) if self._flushes else []:
                self._feed(
                    {"type": "timestamps", "context_id": context_id, "word_timestamps": stamps}
                )
            self._feed({"type": "done", "context_id": context_id})

    async def close(self):
        self.state = State.CLOSED

    async def __aiter__(self):
        while True:
            yield await self._incoming.get()


class FakeCartesia:
    """Stands in for Cartesia's websocket API and records the requests."""

    def __init__(
        self,
        monkeypatch,
        flushes: list[list[dict]] | None = None,
        connection_error: dict | None = None,
        stale_error: dict | None = None,
        current_context_error: bool = False,
    ):
        self.requests: list[dict] = []
        self._flushes = list(flushes or [])
        self._connection_error = connection_error
        self._stale_error = stale_error
        self._current_context_error = current_context_error
        monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", self.connect)

    async def connect(self, uri: str, **kwargs):
        return FakeCartesiaWebsocket(
            self.requests,
            self._flushes,
            self._connection_error,
            stale_error=self._stale_error,
            current_context_error=self._current_context_error,
        )

    @property
    def transcripts(self) -> list[dict]:
        return [r for r in self.requests if r.get("transcript")]

    @property
    def flushed_context_ids(self) -> list[str]:
        return [r["context_id"] for r in self.requests if r.get("continue") is False]


async def _run(service, frames: list[Frame], **kwargs):
    return await asyncio.wait_for(run_test(service, frames_to_send=frames, **kwargs), timeout=10)


async def _spoken_words(
    monkeypatch, language: str, frames: list[Frame], flushes: list[list[dict]]
) -> list[TTSTextFrame]:
    """Speak ``frames`` through a server answering with ``flushes``; return the words."""
    FakeCartesia(monkeypatch, flushes)
    service = CartesiaTTSService(
        api_key="test",
        sample_rate=24000,
        settings=CartesiaTTSService.Settings(voice="voice", language=language),
    )
    down, _ = await _run(service, [*frames, SleepFrame(sleep=0.2)])
    return [f for f in down if isinstance(f, TTSTextFrame)]


def _texts(words: list[TTSTextFrame]) -> list[str]:
    return [f.text for f in words]


def _start_offsets(words: list[TTSTextFrame]) -> list[float]:
    """Each word's start, in seconds after the first word's."""
    pts = [f.pts or 0 for f in words]
    return [(p - pts[0]) / 1e9 for p in pts]


def _context_text(words: list[TTSTextFrame]) -> str:
    return concatenate_aggregated_text(
        [
            TextPartForConcatenation(
                f.raw_text or f.text, includes_inter_part_spaces=f.includes_inter_frame_spaces
            )
            for f in words
            if f.append_to_context
        ]
    )


def _reply(*texts: str) -> list[Frame]:
    return [
        LLMFullResponseStartFrame(),
        *(LLMTextFrame(t) for t in texts),
        LLMFullResponseEndFrame(),
    ]


async def _request_payload(
    monkeypatch, service_cls, settings, frames: list[Frame] | None = None
) -> dict:
    """The request a service sends for "Hello" after ``frames``."""
    server = FakeCartesia(monkeypatch)
    session = MagicMock()
    response = MagicMock(status=200, read=AsyncMock(return_value=b"\x00\x00"))
    session.post.return_value.__aenter__.return_value = response
    if service_cls is CartesiaTTSService:
        service = CartesiaTTSService(api_key="test", sample_rate=24000, settings=settings)
    else:
        service = CartesiaHttpTTSService(
            api_key="test", sample_rate=24000, aiohttp_session=session, settings=settings
        )
    await _run(service, [*(frames or []), TTSSpeakFrame("Hello"), SleepFrame(sleep=0.1)])
    if service_cls is CartesiaTTSService:
        return server.transcripts[0]
    return session.post.call_args.kwargs["json"]


@pytest.mark.parametrize(
    "language, expected",
    [
        (Language.ES, "es"),
        (Language.ES_MX, "es-MX"),
        (Language.EN_GB, "en-GB"),
        (Language.ES_AR, "es-AR"),
        (Language.ZH_TW, "zh"),
        (Language.ES_BO, "es"),
        (Language.DE_CH, "de"),
        (Language.NB, "no"),
        (Language.NB_NO, "no-NO"),
        (Language.FIL, "tl"),
        (Language.FIL_PH, "tl-PH"),
    ],
)
def test_language_to_cartesia_language_keeps_supported_locales(language, expected):
    assert language_to_cartesia_language(language) == expected


@pytest.mark.asyncio
async def test_connection_error_without_context_id_pushes_an_error_frame(monkeypatch):
    FakeCartesia(
        monkeypatch,
        connection_error={"type": "error", "status_code": 401, "error": "Invalid API key"},
    )
    service = CartesiaTTSService(
        api_key="test",
        sample_rate=24000,
        settings=CartesiaTTSService.Settings(voice="voice", language="en"),
    )
    _, up = await _run(service, [*_reply("Hello"), SleepFrame(sleep=0.3)])
    errors = [f for f in up if isinstance(f, ErrorFrame)]
    assert any("Invalid API key" in e.error for e in errors)


@pytest.mark.asyncio
async def test_error_for_the_live_context_stops_it_and_pushes_an_error_frame(monkeypatch):
    FakeCartesia(monkeypatch, current_context_error=True)
    service = CartesiaTTSService(
        api_key="test",
        sample_rate=24000,
        settings=CartesiaTTSService.Settings(voice="voice", language="en"),
    )
    down, up = await _run(service, [*_reply("Hello"), SleepFrame(sleep=0.3)])
    errors = [f for f in up if isinstance(f, ErrorFrame)]
    assert any("context failed" in e.error for e in errors)
    assert any(isinstance(f, TTSStoppedFrame) for f in down)


@pytest.mark.asyncio
async def test_error_for_an_ended_context_is_dropped_and_playback_continues(monkeypatch):
    """A stale-context error must not surface or disturb the live turn.

    Reporting it would push an ErrorFrame (which upstream first-turn
    handling takes as this turn failing) and clear the playing context's
    ownership. The live turn's audio still arrives and plays.
    """
    FakeCartesia(
        monkeypatch,
        stale_error={"type": "error", "context_id": "expired-context", "error": "stale boom"},
    )
    service = CartesiaTTSService(
        api_key="test",
        sample_rate=24000,
        settings=CartesiaTTSService.Settings(voice="voice", language="en"),
    )
    down, up = await _run(service, [*_reply("Hello"), SleepFrame(sleep=0.3)])
    errors = [f for f in up if isinstance(f, ErrorFrame)]
    assert not any("stale boom" in e.error for e in errors)
    assert any(isinstance(f, TTSAudioRawFrame) for f in down)


@pytest.mark.asyncio
@pytest.mark.parametrize("service_cls", [CartesiaTTSService, CartesiaHttpTTSService])
@pytest.mark.parametrize("model", ["sonic-3.6", "sonic-3"])
@pytest.mark.parametrize(
    "language, expected",
    [(Language.ES_MX, "es-MX"), ("en-GB", "en-GB"), (Language.DE_CH, "de"), (None, None)],
)
@pytest.mark.parametrize("update", [False, True])
async def test_requests_send_the_mapped_language(
    monkeypatch, service_cls, model, language, expected, update
):
    settings = service_cls.Settings(
        model=model, voice="voice", language="en" if update else language
    )
    frames = (
        [TTSUpdateSettingsFrame(delta=service_cls.Settings(language=language))] if update else []
    )

    payload = await _request_payload(monkeypatch, service_cls, settings, frames)

    assert payload.get("language") == expected
    assert "locale" not in payload


@pytest.mark.asyncio
@pytest.mark.parametrize("service_cls", [CartesiaTTSService, CartesiaHttpTTSService])
@pytest.mark.parametrize("accent, expected", [("british", "british"), (None, None)])
async def test_requests_send_the_accent_only_when_set(monkeypatch, service_cls, accent, expected):
    settings = service_cls.Settings(voice="voice", accent=accent)

    payload = await _request_payload(monkeypatch, service_cls, settings)

    assert payload.get("accent", "unset") == (expected or "unset")


@pytest.mark.asyncio
@pytest.mark.parametrize("service_cls", [CartesiaTTSService, CartesiaHttpTTSService])
@pytest.mark.parametrize("normalization, expected", [("off", "off"), (None, None)])
async def test_requests_send_the_normalization_only_when_set(
    monkeypatch, service_cls, normalization, expected
):
    settings = service_cls.Settings(voice="voice", normalization=normalization)

    payload = await _request_payload(monkeypatch, service_cls, settings)

    assert payload.get("normalization", "unset") == (expected or "unset")


def _token_service(**settings) -> CartesiaTTSService:
    return CartesiaTTSService(
        api_key="test",
        sample_rate=24000,
        text_aggregation_mode=TextAggregationMode.TOKEN,
        settings=CartesiaTTSService.Settings(model="sonic-3.6", voice="voice", **settings),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "language, delta, expected, rotated",
    [
        ("en-US", {"language": "en-GB"}, "en-GB", True),
        ("en-US", {"language": Language.ES_MX}, "es-MX", True),
        ("en-US", {"language": Language.DE_CH}, "de", True),
        ("en-US", {"language": "en-US"}, "en-US", False),
    ],
)
async def test_locale_update_rotates_context(monkeypatch, language, delta, expected, rotated):
    server = FakeCartesia(monkeypatch)

    await _run(
        _token_service(language=language),
        [
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hello"),
            TTSUpdateSettingsFrame(delta=CartesiaTTSService.Settings(**delta)),
            LLMTextFrame(" there"),
            LLMFullResponseEndFrame(),
            SleepFrame(sleep=0.1),
        ],
    )

    before, after = server.transcripts
    assert (after["context_id"] != before["context_id"]) is rotated
    # The old context is flushed when the change rotates it, otherwise at the end.
    assert server.flushed_context_ids[0] == before["context_id"]
    assert len(server.flushed_context_ids) == (2 if rotated else 1)
    assert after["language"] == expected


@pytest.mark.asyncio
async def test_voice_change_finalizes_and_rescues_prefix(monkeypatch):
    """A mid-reply voice/model/language change re-mints the turn context. The old
    context's still-pending sentence must be finalized first, or the already-heard
    prefix's word-timestamps land on no slot and drop out of the transcript.
    """
    # The word timestamp for the prefix arrives on the old context once it's flushed.
    server = FakeCartesia(monkeypatch, flushes=[[_timestamps(["Hi"])]])

    down, _ = await _run(
        _token_service(language=Language.EN),
        [
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hi"),
            LLMTextFrame(" there"),
            TTSUpdateSettingsFrame(delta=CartesiaTTSService.Settings(voice="voiceB")),
            SleepFrame(sleep=0.2),
            LLMFullResponseEndFrame(),
        ],
    )

    old_context_id = server.transcripts[0]["context_id"]
    assert server.flushed_context_ids[0] == old_context_id
    assert any(type(f) is AggregatedTextFrame and f.text == "Hi there" for f in down)
    words = [f for f in down if isinstance(f, TTSTextFrame)]
    assert [(f.text, f.context_id) for f in words][:1] == [("Hi", old_context_id)]
    progress = [f for f in down if isinstance(f, AggregatedTextProgressFrame)]
    assert [f.accumulated_text for f in progress][:1] == ["Hi"]


@pytest.mark.asyncio
async def test_non_remint_change_does_not_finalize(monkeypatch):
    # A change that does not re-mint the context (e.g. pronunciation_dict_id)
    # must NOT finalize, which would prematurely promote and mis-segment the
    # ongoing reply.
    server = FakeCartesia(monkeypatch)

    down, _ = await _run(
        _token_service(language=Language.EN),
        [
            LLMFullResponseStartFrame(),
            LLMTextFrame("Hi"),
            LLMTextFrame(" there"),
            TTSUpdateSettingsFrame(
                delta=CartesiaTTSService.Settings(pronunciation_dict_id="dict-1")
            ),
            LLMTextFrame(" friend."),
            LLMFullResponseEndFrame(),
            SleepFrame(sleep=0.1),
        ],
    )

    context_ids = {r["context_id"] for r in server.transcripts}
    assert len(context_ids) == 1
    assert server.flushed_context_ids == list(context_ids)
    assert server.transcripts[-1]["pronunciation_dict_id"] == "dict-1"
    sentences = [f.text for f in down if type(f) is AggregatedTextFrame]
    assert sentences == ["Hi there friend."]


@pytest.mark.asyncio
async def test_word_timestamps_keep_their_ends(monkeypatch):
    """Word ends Cartesia reports go along with their words, tags stripped, so the
    next context's words start where these end."""
    words = await _spoken_words(
        monkeypatch,
        "en",
        [TTSSpeakFrame("Hello world"), TTSSpeakFrame("Bye")],
        [
            [
                _timestamps(
                    ["Hello", '<break time="1s"/>', "world"], [0.0, 0.4, 1.4], [0.4, 1.4, 1.8]
                )
            ],
            [_timestamps(["Bye"], [0.0], [0.3])],
        ],
    )

    assert _texts(words) == ["Hello", "world", "Bye"]
    assert _start_offsets(words) == pytest.approx([0.0, 1.4, 1.8])


@pytest.mark.asyncio
async def test_cartesia_chinese_word_timestamps_keep_one_entry_per_character(monkeypatch):
    words = await _spoken_words(
        monkeypatch,
        "zh",
        [TTSSpeakFrame("你好。")],
        [[_timestamps(["你", "好", "。"], [0.0, 0.1, 0.2])]],
    )

    # The final mark goes with the character before it.
    assert _texts(words) == ["你", "好。"]
    assert _start_offsets(words) == pytest.approx([0.0, 0.1])


@pytest.mark.asyncio
async def test_cartesia_japanese_word_timestamps_keep_one_entry_per_character(monkeypatch):
    words = await _spoken_words(
        monkeypatch,
        "ja",
        [TTSSpeakFrame("こんにちは。")],
        [[_timestamps(["こ", "ん", "に", "ち", "は", "。"], [0.0, 0.1, 0.2, 0.3, 0.4, 0.5])]],
    )

    assert _texts(words) == ["こ", "ん", "に", "ち", "は。"]
    assert _start_offsets(words) == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.4])


@pytest.mark.asyncio
async def test_cartesia_korean_word_timestamps_preserve_words_and_timestamps(monkeypatch):
    words = await _spoken_words(
        monkeypatch,
        "ko",
        [TTSSpeakFrame("안녕하세요 반갑습니다")],
        [[_timestamps(["안녕하세요", "반갑습니다"], [0.0, 0.2])]],
    )

    assert _texts(words) == ["안녕하세요", "반갑습니다"]
    assert _start_offsets(words) == pytest.approx([0.0, 0.2])


@pytest.mark.asyncio
async def test_cartesia_korean_word_timestamps_do_not_join_latin_and_hangul(monkeypatch):
    words = await _spoken_words(
        monkeypatch,
        "ko",
        [TTSSpeakFrame("AI 어시스턴트입니다.")],
        [[_timestamps(["AI", "어시스턴트입니다."], [3.7026982, 4.1999383])]],
    )

    assert _texts(words) == ["AI", "어시스턴트입니다."]
    assert _start_offsets(words) == pytest.approx([0.0, 4.1999383 - 3.7026982])


@pytest.mark.asyncio
async def test_cartesia_japanese_timestamp_groups_reassemble_without_spaces(monkeypatch):
    words = await _spoken_words(
        monkeypatch,
        "ja",
        [TTSSpeakFrame("こんにちは、私はあなたの")],
        [
            [
                _timestamps(["こ", "ん", "に", "ち", "は", "、", "私"]),
                _timestamps(["は", "あ", "な", "た", "の"]),
            ]
        ],
    )

    assert _context_text(words) == "こんにちは、私はあなたの"


@pytest.mark.asyncio
async def test_cartesia_chinese_timestamp_groups_reassemble_without_spaces(monkeypatch):
    words = await _spoken_words(
        monkeypatch,
        "zh",
        [TTSSpeakFrame("你好，我是你的智能")],
        [[_timestamps(["你", "好", "，", "我", "是"]), _timestamps(["你", "的", "智", "能"])]],
    )

    assert _context_text(words) == "你好，我是你的智能"


@pytest.mark.asyncio
async def test_cartesia_korean_timestamp_groups_reassemble_with_spaces(monkeypatch):
    words = await _spoken_words(
        monkeypatch,
        "ko",
        [TTSSpeakFrame("저는 여러분의 AI 어시스턴트입니다.")],
        [
            [
                _timestamps(["저는"]),
                _timestamps(["여러분의"]),
                _timestamps(["AI", "어시스턴트입니다."]),
            ]
        ],
    )

    assert _context_text(words) == "저는 여러분의 AI 어시스턴트입니다."


@pytest.mark.asyncio
async def test_cartesia_spell_tag_keeps_its_word_attached_to_following_punctuation(monkeypatch):
    words = await _spoken_words(
        monkeypatch,
        "en",
        [TTSSpeakFrame("Call <spell>1234</spell>.")],
        [[_timestamps(["Call", "<spell>1234</spell>."])]],
    )

    assert _texts(words) == ["Call", "1234."]


@pytest.mark.asyncio
async def test_cartesia_tag_between_two_words_keeps_them_separated(monkeypatch):
    words = await _spoken_words(
        monkeypatch,
        "en",
        [TTSSpeakFrame("Dial to <spell>1234</spell>")],
        [[_timestamps(["Dial", "to<spell>1234</spell>"])]],
    )

    assert _texts(words) == ["Dial", "to 1234"]


@pytest.mark.asyncio
async def test_cartesia_tag_only_token_is_dropped(monkeypatch):
    words = await _spoken_words(
        monkeypatch,
        "en",
        [TTSSpeakFrame("Hi there")],
        [[_timestamps(["Hi", "there", '<break time="80ms"/>'], [0.0, 0.2, 0.3])]],
    )

    assert _texts(words) == ["Hi", "there"]


@pytest.mark.asyncio
async def test_cartesia_laughter_token_is_kept(monkeypatch):
    """It marks when the laughter sound is performed."""
    words = await _spoken_words(
        monkeypatch,
        "en",
        [TTSSpeakFrame("ancient. [laughter] Let")],
        [[_timestamps(["ancient.", "[laughter]", "Let"], [0.0, 0.5, 1.0])]],
    )

    assert _texts(words) == ["ancient.", "[laughter]", "Let"]
    assert _start_offsets(words) == pytest.approx([0.0, 0.5, 1.0])


class TestCartesiaExpressionAdapter:
    def test_capabilities(self):
        capabilities = CartesiaExpressionAdapter().capabilities()
        delivery = [term.name for term in capabilities.delivery]
        assert "excited" in delivery
        assert "neutral" not in delivery
        assert [term.name for term in capabilities.sounds] == ["laughter"]
        assert capabilities.delivery_scope == DeliveryScope.SENTENCE
        assert not capabilities.emphasis

    def test_emotion_formatted_where_it_changes(self):
        adapter = CartesiaExpressionAdapter()
        assert adapter.format_text("Hi.", ["excited"], None) == '<emotion value="excited"/> Hi.'
        assert adapter.format_text("Hi.", ["excited"], ["excited"]) == "Hi."
        assert adapter.format_text("Hi.", ["sad"], ["excited"]) == '<emotion value="sad"/> Hi.'
        assert adapter.format_text("Hi.", [], None) == "Hi."

    def test_return_to_baseline_formats_neutral(self):
        adapter = CartesiaExpressionAdapter()
        assert adapter.format_text("Hi.", [], ["sad"]) == '<emotion value="neutral"/> Hi.'

    def test_of_several_delivery_names_the_first_is_formatted(self):
        adapter = CartesiaExpressionAdapter()
        assert adapter.format_text("Hi.", ["sad", "calm"], None) == '<emotion value="sad"/> Hi.'
        assert adapter.format_text("Hi.", ["sad", "tired"], ["sad", "calm"]) == "Hi."

    def test_slow_and_fast_set_the_speed_not_the_emotion(self):
        adapter = CartesiaExpressionAdapter()
        assert {"slow", "fast"} <= {term.name for term in adapter.capabilities().delivery}
        assert adapter.format_text("Hi.", ["slow", "sad"], None) == '<emotion value="sad"/> Hi.'
        assert adapter.format_text("Hi.", ["sad", "slow"], ["sad"]) == "Hi."
        assert adapter.request_settings(["sad", "slow"]) == {"speed": 0.7}
        assert adapter.request_settings(["fast"]) == {"speed": 1.3}
        assert adapter.request_settings(["sad"]) == {}

    def test_sounds_and_pauses(self):
        adapter = CartesiaExpressionAdapter()
        assert adapter.format_sound("laughter") == " [laughter] "
        assert adapter.format_pause(600) == ' <break time="600ms"/> '


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "generation_config, text, expected",
    [
        (None, "<<slow>> Hello.", {"speed": 0.7}),
        (GenerationConfig(volume=1.2), "<<fast>> Hello.", {"volume": 1.2, "speed": 1.3}),
        # Without a speed delivery, the configured speed is kept.
        (GenerationConfig(speed=0.9), "Hello.", {"speed": 0.9}),
        (None, "Hello.", None),
    ],
)
async def test_a_request_in_a_speed_delivery_states_its_speed(
    monkeypatch, generation_config, text, expected
):
    server = FakeCartesia(monkeypatch)
    service = CartesiaTTSService(
        api_key="test",
        sample_rate=24000,
        settings=CartesiaTTSService.Settings(voice="voice", generation_config=generation_config),
    )

    await _run(
        service,
        [*_reply(text), SleepFrame(sleep=0.1)],
        pipeline_params=PipelineParams(enable_expressive_conversation=True),
    )

    [request] = server.transcripts
    assert request.get("generation_config") == expected


@pytest.mark.asyncio
async def test_cartesia_spell_token_matches_the_text_sent_for_synthesis(monkeypatch):
    """Every normalized token has to be recognised by the word tracker.

    A token the tracker cannot place force-completes the slot, which emits all the
    text left unspoken, synthesis tags included, as one TTSTextFrame, ending the
    turn's word-level tracking.
    """
    text = "Hello, I love to <spell>1234</spell>."

    words = await _spoken_words(
        monkeypatch,
        "en",
        [TTSSpeakFrame(text)],
        [[_timestamps(["Hello,", "I", "love", "to", "<spell>1234</spell>."])]],
    )

    assert _texts(words) == ["Hello,", "I", "love", "to", "1234."]


@pytest.mark.asyncio
async def test_cjk_marks_attach_to_the_preceding_character(monkeypatch):
    """Cartesia reports a Japanese sentence's final mark as its own token. Each mark
    must reach the conversation context exactly once, whether it arrives with the
    character before it or opens the next timestamps message.
    """
    words = await _spoken_words(
        monkeypatch,
        "ja",
        [TTSSpeakFrame("です。歯科")],
        [[_timestamps(["で", "す", "。"]), _timestamps(["歯", "科"])]],
    )

    assert _texts(words) == ["で", "す。", "歯", "科"]
    assert all(f.includes_inter_frame_spaces for f in words)


@pytest.mark.asyncio
async def test_cjk_context_matches_llm_text(monkeypatch):
    sentences = ["です。", "歯科ですか？"]

    words = await _spoken_words(
        monkeypatch,
        "ja",
        _reply(*sentences),
        [
            [
                _timestamps(["で", "す", "。"]),
                _timestamps(["歯", "科"]),
                _timestamps(["で", "す"]),
                _timestamps(["か"]),
                _timestamps(["？"]),
            ]
        ],
    )

    assert _context_text(words) == "".join(sentences)


@pytest.mark.asyncio
async def test_thai_marks_attach_to_the_preceding_character(monkeypatch):
    """Cartesia reports Thai one character at a time, one message per word.

    Each vowel or tone mark and each punctuation mark is a token of its own, and
    the spaces between phrases are never reported. The batches below are
    Cartesia's output for these sentences.
    """
    words = await _spoken_words(
        monkeypatch,
        "th-TH",
        [TTSSpeakFrame("สวัสดีค่ะ!")],
        [[_timestamps(["ส", "ว", "ั", "ส", "ด", "ี"]), _timestamps(["ค", "่", "ะ", "!"])]],
    )

    assert _texts(words) == ["ส", "วั", "ส", "ดี", "ค่", "ะ!"]
    assert all(f.includes_inter_frame_spaces for f in words)


@pytest.mark.asyncio
async def test_thai_spaces_between_phrases_reach_the_transcript(monkeypatch):
    sentence = "สวัสดีค่ะ คุณต้องการความช่วยเหลืออะไรคะ"

    words = await _spoken_words(
        monkeypatch,
        "th-TH",
        [TTSSpeakFrame(sentence)],
        [
            [
                _timestamps(["ส", "ว", "ั", "ส", "ด", "ี"]),
                _timestamps(["ค", "่", "ะ"]),
                _timestamps(["ค", "ุ", "ณ"]),
                _timestamps(["ต", "้", "อ", "ง", "ก", "า", "ร"]),
                _timestamps(["ค", "ว", "า", "ม", "ช", "่", "ว", "ย", "เ", "ห", "ล", "ื", "อ"]),
                _timestamps(["อ", "ะ", "ไ", "ร"]),
                _timestamps(["ค", "ะ"]),
            ]
        ],
    )

    assert _context_text(words) == sentence
    assert "".join(f.text for f in words) == sentence


@pytest.mark.asyncio
async def test_thai_numbers_and_latin_letters_keep_their_spaces(monkeypatch):
    sentence = "ราคา 500 บาท VAT"

    words = await _spoken_words(
        monkeypatch,
        "th-TH",
        [TTSSpeakFrame(sentence)],
        [
            [
                _timestamps(["ร", "า", "ค", "า"]),
                _timestamps(["500"]),
                _timestamps(["บ", "า", "ท"]),
                _timestamps(["V", "A", "T"]),
            ]
        ],
    )

    assert _context_text(words) == sentence
    assert "".join(f.text for f in words) == sentence


@pytest.mark.asyncio
async def test_spell_tag_aggregator_keeps_the_settings_language(monkeypatch):
    # French doesn't end a sentence at the abbreviation "env.", English does.
    server = FakeCartesia(monkeypatch)
    service = CartesiaTTSService(
        api_key="test-api-key",
        sample_rate=24000,
        settings=CartesiaTTSService.Settings(voice="voice", language=Language.FR),
    )

    await _run(service, [*_reply("C'est env. 5 km. "), SleepFrame(sleep=0.1)])

    assert [r["transcript"].strip() for r in server.transcripts] == ["C'est env. 5 km."]
