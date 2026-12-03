#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The sections a voice agent is configured with.

Each section groups what belongs together: the services, the first turn,
turn-taking, features, and the agent's own processors. They hold plain values
and Pipecat objects, so an agent can be built from data as easily as in code.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pipecat.audio.filters.base_audio_filter import BaseAudioFilter
from pipecat.audio.vad.vad_analyzer import VADAnalyzer
from pipecat.classifiers.base_classifier import BaseClassifier
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.turns.user_mute import BaseUserMuteStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies


class CascadeServices(BaseModel):
    """The services a cascade agent hears, thinks and speaks with.

    Each can be any frame processor in a service's place. A list gives ordered
    failover: the first is used, and the next takes over when the active one
    stops working.

    Parameters:
        stt: The speech-to-text service.
        llm: The LLM service. Not used when other agents answer the user.
        tts: The text-to-speech service. Not used when other agents answer
            the user.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    stt: FrameProcessor | list[FrameProcessor]
    llm: FrameProcessor | list[FrameProcessor] | None = None
    tts: FrameProcessor | list[FrameProcessor] | None = None


class FirstTurn(BaseModel):
    """What happens when the client connects.

    Without a first turn, the user speaks first.

    Parameters:
        type: ``"greeting"`` speaks ``text`` as it is; ``"llm"`` runs the LLM,
            with ``instruction`` as a one-turn instruction when given.
        text: What a greeting says.
        instruction: What the LLM is told to do for its first reply, e.g.
            ``"Greet the user and ask how you can help."``.
    """

    type: Literal["greeting", "llm"]
    text: str | None = None
    instruction: str | None = None

    @model_validator(mode="after")
    def _check_text(self) -> "FirstTurn":
        if self.type == "greeting" and not self.text:
            raise ValueError("a greeting first turn needs text")
        return self

    @classmethod
    def greeting(cls, text: str) -> "FirstTurn":
        """Speak ``text`` when the client connects.

        Args:
            text: What the bot says.

        Returns:
            The first turn.
        """
        return cls(type="greeting", text=text)

    @classmethod
    def llm(cls, instruction: str | None = None) -> "FirstTurn":
        """Run the LLM when the client connects.

        Args:
            instruction: What the LLM is told to do for its first reply.

        Returns:
            The first turn.
        """
        return cls(type="llm", instruction=instruction)


class Turns(BaseModel):
    """How the agent decides when the user starts and stops a turn.

    Parameters:
        strategies: The user turn strategies. When None, the agent's default:
            smart turn with incomplete user turns filtered, keeping an STT
            service's own turn detection. Give ``UserTurnStrategies()`` for
            smart turn alone.
        mute: Strategies that mute the user, such as while a function call
            runs.
        vad: The VAD analyzer. When None, a Silero VAD runs while the turn
            strategies need one.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    strategies: UserTurnStrategies | None = None
    mute: list[BaseUserMuteStrategy] = Field(default_factory=list)
    vad: VADAnalyzer | None = None


class Idle(BaseModel):
    """What the bot says when the user has been quiet for a while.

    Parameters:
        after_secs: Seconds of quiet, on the user's turn, before the bot speaks.
        message: What the bot says.
    """

    after_secs: float
    message: str


class Voicemail(BaseModel):
    """Leave a message when the call goes to voicemail.

    The first turn waits until the call is known to have reached a person.

    Parameters:
        message: What the bot says to the voicemail before it hangs up.
        classifier: What decides between a person and a voicemail.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    message: str
    classifier: BaseClassifier


class Features(BaseModel):
    """Behaviors the agent adds to the conversation.

    Parameters:
        noise_suppression: Whether to filter noise from the user's audio, or
            the filter to use. When True, Krisp is used if it's available,
            unless the transport already has an input filter.
        wait_reassurance: Whether the bot says something while background work
            runs: an asynchronous tool, a backend, or other workers.
        idle: What the bot says when the user has been quiet for a while.
        voicemail: The message to leave when the call goes to voicemail.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    noise_suppression: bool | BaseAudioFilter = True
    wait_reassurance: bool = True
    idle: Idle | None = None
    voicemail: Voicemail | None = None


class CascadeProcessors(BaseModel):
    """Processors of your own, in a cascade agent's pipeline.

    Each slot is a list, kept in order::

        input → [before_stt] → stt → [after_stt] → user aggregator → [before_llm] → llm
              → [before_tts] → tts → [after_tts] → output → [after_output] → assistant aggregator

    Parameters:
        before_stt: For the user's audio, before speech-to-text, e.g. to
            record or analyze it.
        after_stt: For the transcriptions, before the user aggregator, e.g. to
            filter or redact them.
        before_llm: For the context, before each inference, e.g. to add
            retrieved documents or check the input.
        before_tts: For the LLM's text, before text-to-speech, e.g. to change
            pronunciation.
        after_tts: For the synthesized audio, before the output, e.g. an
            avatar's video service.
        after_output: For what was sent to the user, before the assistant
            aggregator, e.g. an audio recorder.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    before_stt: list[FrameProcessor] = Field(default_factory=list)
    after_stt: list[FrameProcessor] = Field(default_factory=list)
    before_llm: list[FrameProcessor] = Field(default_factory=list)
    before_tts: list[FrameProcessor] = Field(default_factory=list)
    after_tts: list[FrameProcessor] = Field(default_factory=list)
    after_output: list[FrameProcessor] = Field(default_factory=list)
