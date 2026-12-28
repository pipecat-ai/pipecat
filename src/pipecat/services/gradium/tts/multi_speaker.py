#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Gradium multi-speaker Text-to-Speech service."""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

from loguru import logger

from pipecat.adapters.tts.services.gradium_adapter import GradiumExpressionAdapter
from pipecat.frames.frames import TextType, TTSTextFrame
from pipecat.services.gradium.tts.common import GradiumTTSBase
from pipecat.services.gradium.utils import GradiumLogLevel
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TextAggregationMode
from pipecat.utils.text.speakers import speaker_index, tts_speaker
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given

DEFAULT_VOICES = ["ShNU5dzYbQnT1B5z", "4SZHfMpw-p46Ywgs"]

# Gradium markup the expression adapter holds in ``<...>`` for word tracking: a
# backchannel, a bracketed tag, or the asterisks of emphasis.
_HELD_TAG = re.compile(r"<(\[\[[^\]<>]*\]\]|\[[^\]<>]*\])>")
_HELD_EMPHASIS = "<**>"
# The spaces around held markup that word tracking crosses with it: after it,
# before the word it is attached to, and between a tag, a pause included, and
# markup after it. Emphasis opens and closes with the same asterisks, and only
# the opening ones, at the start or after a space or tag, are attached to the
# word after them.
_HELD_MARKUP_SPACE = re.compile(
    r"(<\[\[?[^\]<>]*\]\]?>|(?:^|(?<=[ \t>]))<\*\*>)[ \t]+"
    r"|(?<=>)(?<![^ \t>]<\*\*>)[ \t]+(?=<\[|<\*\*>)"
)
# A pause attached to the markup after it, given its space back for Gradium.
_ATTACHED_PAUSE = re.compile(r"(?<=/>)(?=\S)")
# A tag, and what stands for a space within one in the text tracked: word
# tracking splits text at spaces, so a tag holding one would be cut in two.
_TAG = re.compile(r"<[^<>]*>")
_TAG_SPACE = "\u00b7"
# The words of a backchannel, to tell it from another speaker's word.
_WORDS = re.compile(r"[\w']+")
# How many words ahead the server can report a backchannel.
_BACKCHANNEL_LOOKAHEAD = 2
# A backchannel can't open a turn: the server fails the session.
_LEADING_BACKCHANNEL = re.compile(r"^\s*\[\[.*?\]\]\s*")
# The tokens of sent text: a backchannel, a bracketed tag, other markup, or a word.
_TOKEN = re.compile(r"\[\[.*?\]\]|\[[^\[\]]*\]|<[^>]*>|[^\s\[<]+")
# Bracketed tags the model speaks, and so reports as words.
_SOUNDS = {f"[{term.name}]" for term in GradiumExpressionAdapter().capabilities().sounds}
# Markup the server fails the session on: a backchannel holding markup (text
# the LLM made up in three brackets included), a backchannel right after
# another, and a sound with a scale.
_MALFORMED_BACKCHANNEL = re.compile(r"\[\[[^\]]*?[\[<>~].*?\]\]\]*")
_REPEATED_BACKCHANNEL = re.compile(r"(\[\[.*?\]\])(?:\s*\[\[.*?\]\])+")
_SCALED_SOUND = re.compile(r"\[(\w+):[^\]]*\]")


@dataclass
class _Token:
    """A token of sent text, waiting to be heard.

    Parameters:
        kind: ``"word"``, spoken by ``speaker``; ``"tag"``, markup the model
            performs without speaking it, such as an emotion; or
            ``"backchannel"``, said by another speaker during ``speaker``'s line.
        text: The token as sent.
        speaker: The speaker whose line the token is in.
        heard: For a backchannel, whether the server reported it already,
            ahead of the words before it.
    """

    kind: str
    text: str
    speaker: int
    heard: bool = False


def _says(msg: dict[str, Any], token: _Token) -> bool:
    """Whether the server's word is the backchannel ``token``: the same words."""
    return _WORDS.findall(msg["text"].lower()) == _WORDS.findall(token.text.lower())


def _backchannel_ahead(expected: Iterable[_Token], msg: dict[str, Any]) -> _Token | None:
    """The backchannel of the line ahead that ``msg`` says, a word or so early."""
    line = None
    words = 0
    for token in expected:
        line = token.speaker if line is None else line
        if token.speaker != line or words > _BACKCHANNEL_LOOKAHEAD:
            return None
        if token.kind == "backchannel" and not token.heard and _says(msg, token):
            return token
        words += token.kind == "word"
    return None


def _tokens(text: str, speaker: int) -> list[_Token]:
    """Split sent text into the tokens the server's word replies are matched to."""
    tokens = []
    for token in _TOKEN.findall(text):
        if token.startswith("[["):
            tokens.append(_Token("backchannel", token, speaker))
        elif token.startswith("<"):
            continue  # Markup word tracking already passes over.
        elif token.startswith("[") and token.lower() not in _SOUNDS:
            tokens.append(_Token("tag", token, speaker))
        else:
            tokens.append(_Token("word", token, speaker))
    return tokens


@dataclass
class GradiumMultiSpeakerTTSSettings(TTSSettings):
    """Settings for GradiumMultiSpeakerTTSService.

    ``voice`` is unused and always None: ``voices`` replaces it.

    The model settings below are sent with each request; None leaves a value to
    the server, and a change applies from the next request.

    Parameters:
        voices: One voice ID per speaker, speaker 0 first.
        temp: Sampling temperature. Lower is more deterministic, 0.0 fully so.
            The server's default is 0.7.
        padding_bonus: How much a speaker pauses within a turn, from -5 to 5:
            negative pauses less, positive more. The server's default is 0.0;
            -0.75 suits conversation.
        rewrite_rules: Text rewriting applied before synthesis: a language
            (``"en"``, ``"fr"``, ``"fr-be"``, ``"fr-ch"``, ``"de"``, ``"es"``,
            ``"pt"``) enables all of its rules, ``"none"`` disables rewriting.
            The server's default is the voice's language.
        turn_gap: How long the next speaker may wait after the previous
            speaker's last word, in 80 ms frames, from 0 to 250. The model picks
            the moment within that window.
    """

    voices: list[str] | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    temp: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    padding_bonus: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    rewrite_rules: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    turn_gap: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


class GradiumMultiSpeakerTTSService(GradiumTTSBase):
    """Multi-speaker Text-to-Speech service using Gradium's multi-stream model.

    One model voices several speakers at once, each with its own voice, so a
    dialogue sounds like a conversation, with the timing, overlap and
    backchannels between speakers the model chooses, rather than turns
    synthesized one by one. The speakers' audio comes back as a single mono
    stream.

    The service declares its speakers, by ``speaker_names``, one for each of
    ``voices``, so the LLM is taught to open each line with the speaker's tag,
    ``<s0>`` for the first, and the service voices each speaker's part with
    their voice. Text before the first tag is spoken by the first speaker::

        <s0>Welcome back to the show.<s1>Thanks for having me.

    With expressive conversation on, the LLM writes its universal tags for
    delivery, sounds, emphasis, pauses and reactions, which
    :class:`GradiumExpressionAdapter` formats in Gradium's markup. A reaction,
    ``[[react: oh no]]``, has another speaker say those words while the line
    goes on, which Gradium calls a backchannel.

    Each audio context (an LLM response, or a ``TTSSpeakFrame``) is one request
    to the model, so speakers share a conversation only within one, and a
    settings change applies from the next request. Text is reported word by
    word as it is spoken, each word with its speaker; a reaction is reported
    as ``TextType.BACKCHANNEL`` text with the speaker who says it, kept out of
    the context.
    """

    Settings = GradiumMultiSpeakerTTSSettings
    _settings: Settings

    JSON_CONFIG_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {"temp", "padding_bonus", "rewrite_rules", "turn_gap"}
    )
    SETUP_FIELDS: ClassVar[frozenset[str]] = frozenset({"model", "voices"}) | JSON_CONFIG_FIELDS

    def __init__(
        self,
        *,
        api_key: str,
        speaker_names: Sequence[str] | None = None,
        url: str = "wss://api.gradium.ai/api/speech/tts",
        json_config: str | dict[str, Any] | None = None,
        log_level: GradiumLogLevel | None = None,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the Gradium multi-speaker TTS service.

        Args:
            api_key: Gradium API key for authentication.
            speaker_names: Each speaker's name, in the order of ``voices``: the
                names the LLM tags its lines with, and clients get the
                speaker by. Defaults to "Speaker 1", "Speaker 2" and so on.
            url: Gradium websocket API endpoint.
            json_config: Model settings that have no setting of their own, as an
                object or its JSON string, sent with every request. Settings
                take precedence over the same keys here, and
                ``separate_output_streams`` is always off, so the speakers come
                back mixed in one stream.
            log_level: Opt in to the server's log messages, such as a warning
                about an unknown or deprecated ``json_config`` key: the lowest
                level to receive ("debug", "info", "warning" or "error"). They
                are logged at their own level. Off by default.
            settings: Runtime-updatable settings, applied over the defaults.
            **kwargs: Additional arguments passed to parent class.

        Raises:
            ValueError: If ``settings`` leave no voice, a ``json_config``
                string is not a JSON object, or ``text_aggregation_mode`` is
                ``TextAggregationMode.TOKEN``.
        """
        default_settings = self.Settings(
            model="tts-multistream",
            voice=None,
            language=None,
            voices=list(DEFAULT_VOICES),
            temp=None,
            padding_bonus=None,
            rewrite_rules=None,
            turn_gap=None,
        )
        if settings is not None:
            default_settings.apply_update(settings)
        if not assert_given(default_settings.voices):
            raise ValueError("voices must name at least one voice")

        super().__init__(
            api_key=api_key,
            url=url,
            json_config=json_config,
            log_level=log_level,
            settings=default_settings,
            **kwargs,
        )
        # The markup cleanup and word matching read whole sentences, which
        # token aggregation doesn't give.
        if self._text_aggregation_mode == TextAggregationMode.TOKEN:
            raise ValueError(f"{type(self).__name__} needs sentence text aggregation")

        self._speaker_names = list(speaker_names or [])

    def get_expression_adapter(self) -> GradiumExpressionAdapter:
        """The Gradium adapter, with reactions only when another speaker can react.

        Returns:
            The adapter for the current voices.
        """
        return GradiumExpressionAdapter(reactions=bool(self.speakers))

    @property
    def speakers(self) -> list[str] | None:
        """One name for each voice, or None for a single voice."""
        voices = assert_given(self._settings.voices)
        if len(voices) < 2:
            return None
        names = self._speaker_names[: len(voices)]
        return names + [f"Speaker {i + 1}" for i in range(len(names), len(voices))]

    async def on_audio_context_interrupted(self, context_id: str):
        """End the interrupted request on Gradium by reconnecting.

        Gradium has no message that cancels a request, and ends one only after
        speaking all of its text, so an interrupted request would hold one of
        the model's few concurrent sessions, and the next request could be
        refused. Closing the connection ends it at once.

        Args:
            context_id: The interrupted context's ID.
        """
        await super().on_audio_context_interrupted(context_id)
        if context_id in self._requests:
            await self._disconnect()
            await self._connect()

    def _prepare_text_for_tts(self, text: str) -> str:
        """Keep each tag whole for word tracking, held markup attached to the word after it.

        Word tracking splits text at spaces, so a space within a tag, as in
        ``<[[oh no]]>``, is written as ``·``, and the markup the expression
        adapter holds is attached to the word after it, which word tracking
        crosses it with. ``_build_text_msgs`` writes both back for Gradium.

        Args:
            text: The text to prepare.
        """
        text = _TAG.sub(lambda m: m.group(0).replace(" ", _TAG_SPACE), text)
        return super()._prepare_text_for_tts(
            _HELD_MARKUP_SPACE.sub(lambda m: m.group(1) or "", text)
        )

    def _build_setup_msg(self, context_id: str) -> dict[str, Any]:
        """Build the ``setup`` message that opens a request, with every speaker's voice.

        Args:
            context_id: Context ID to use as ``client_req_id``.
        """
        first, *others = assert_given(self._settings.voices)
        setup_msg = {**super()._build_setup_msg(context_id), "voice_id": first}
        # The pipeline plays one stream, so the server mixes the speakers.
        setup_msg["json_config"] = {
            **setup_msg.get("json_config", {}),
            "separate_output_streams": False,
        }
        if others:
            setup_msg["additional_voice_ids"] = others
        return setup_msg

    def _clean_markup(self, text: str) -> str:
        """Remove or fix markup the server fails the session on, with a warning for each.

        Args:
            text: Text for one message.
        """

        def scaled_sound(match: re.Match) -> str:
            sound = f"[{match.group(1)}]"
            return sound if sound.lower() in _SOUNDS else match.group(0)

        for pattern, repl, problem in (
            (_MALFORMED_BACKCHANNEL, "", "a backchannel holding markup"),
            (_REPEATED_BACKCHANNEL, r"\1", "a backchannel right after another"),
            (_SCALED_SOUND, scaled_sound, "a sound with a scale"),
        ):
            cleaned = pattern.sub(repl, text)
            if cleaned != text:
                logger.warning(f"{self}: removed {problem}, which Gradium rejects: {text!r}")
                text = re.sub(r"[ \t]{2,}", " ", cleaned)
        return text

    def _build_text_msgs(self, text: str, context_id: str) -> list[dict[str, Any]]:
        """Build the ``text`` message for one speaker's part, with the speaker's ID.

        Args:
            text: A speaker's part of the text, from :meth:`current_speaker`.
            context_id: Context ID to use as ``client_req_id``.
        """
        request = self._requests[context_id]
        msgs: list[dict[str, Any]] = []
        text = text.replace(_TAG_SPACE, " ")
        text = _HELD_TAG.sub(r"\1 ", text).replace(_HELD_EMPHASIS, "**")
        text = _ATTACHED_PAUSE.sub(" ", text)
        text = re.sub(r"[ \t]{2,}", " ", text)

        speaker = self.current_speaker(context_id)
        speaker_id = speaker_index(speaker) if speaker else 0
        if speaker_id >= request.voices:
            # The voices changed since the request opened with fewer.
            logger.warning(
                f"{self}: no voice for speaker {speaker} in this request, using the first"
            )
            speaker_id = 0
        piece = self._clean_markup(text.strip())
        if request.sent_speaker != speaker_id:
            piece = _LEADING_BACKCHANNEL.sub("", piece)
        if piece:
            msgs.append({**self._build_text_msg(piece, context_id), "speaker_id": speaker_id})
            request.expected.extend(_tokens(piece, speaker_id))
            request.sent_speaker = speaker_id
        return msgs

    async def _report_word(self, msg: dict[str, Any], context_id: str):
        """Report a spoken word as the text sent for it, and a backchannel as its own text.

        The server's words don't line up with the text sent: tags it performs
        never come back, and a backchannel comes back as another speaker's word
        in the middle of a line. Each word is reported as the token it stands
        for, with any tags before it, so word tracking lines up with the text
        sent. A backchannel is reported as text of type
        ``TextType.BACKCHANNEL``, which clients show apart from the line; word
        tracking passes over the reaction it was written as.

        Args:
            msg: The server's ``text`` message, one spoken word.
            context_id: The word's context ID.
        """
        request = self._requests.get(context_id)
        if request is None or not request.expected:
            await super()._report_word(msg, context_id)
            return
        speaker = msg.get("stream_id", 0)
        start = msg["start_s"]
        words: list[tuple[str, float]] = []
        backchannel: str | None = None
        expected = request.expected
        while expected:
            token = expected[0]
            if token.kind == "tag":
                # Word tracking passes over the tag, held in <...> or written
                # as one.
                expected.popleft()
            elif token.kind == "backchannel":
                # Word tracking passes over the reaction tag it stands for.
                expected.popleft()
                if speaker != token.speaker and not token.heard and _says(msg, token):
                    backchannel = msg["text"]
                    break
                # Heard already, or left out by the model: go on to the word.
            elif speaker == token.speaker:
                expected.popleft()
                # A sound is held in <...> too; a stressed word is reported
                # without its asterisks.
                if token.text.lower() not in _SOUNDS:
                    words.append((token.text.replace("**", ""), start))
                break
            else:
                # Another speaker's word: a backchannel of this line heard a
                # word or so early, or nothing written here.
                if ahead := _backchannel_ahead(expected, msg):
                    ahead.heard = True
                    backchannel = msg["text"]
                break
        if words:
            await self.add_word_timestamps(words, context_id)
        if backchannel:
            speakers = self.speakers or []
            frame = TTSTextFrame(
                backchannel,
                text_type=TextType.BACKCHANNEL,
                speaker=tts_speaker(speakers, speaker) if speaker < len(speakers) else None,
            )
            frame.context_id = context_id
            frame.will_be_spoken = True
            frame.append_to_context = False
            await self.append_to_audio_context(context_id, frame)
