#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The sections a voice agent is configured with.

Each section groups what belongs together: the services, the first turn,
turn-taking and features. They hold plain values and Pipecat objects, so an
agent can be built from data as easily as in code.
"""

from dataclasses import dataclass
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


class Recording(BaseModel):
    """Record the call's audio, both sides mixed.

    The agent fires ``on_recording`` with the audio when the call ends.

    Parameters:
        save_to: A folder to also save the recording to, as
            ``<save_to>/<call>.wav``. When None, it is only passed to
            ``on_recording``.
    """

    save_to: str | None = None


class Transcript(BaseModel):
    """Keep a transcript of the conversation.

    The agent fires ``on_transcript`` with each line, user and bot, in order.

    Parameters:
        save_to: A folder to also save the transcript to, as
            ``<save_to>/<call>.txt``, one line per turn. When None, it is only
            passed to ``on_transcript``.
    """

    save_to: str | None = None


class EndCall(BaseModel):
    """Give the LLM a tool to end the call.

    The LLM says goodbye, then calls ``end_call``; the call ends once the
    goodbye has been spoken.

    Parameters:
        message: What the bot says before hanging up. When None, the LLM says
            goodbye in its own words before calling the tool.
    """

    message: str | None = None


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
        recording: Record the call's audio.
        transcript: Keep a transcript of the conversation.
        end_call: Give the LLM a tool to end the call.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    noise_suppression: bool | BaseAudioFilter = True
    wait_reassurance: bool = True
    idle: Idle | None = None
    voicemail: Voicemail | None = None
    recording: Recording | None = None
    transcript: Transcript | None = None
    end_call: EndCall | None = None


@dataclass
class TranscriptMessage:
    """One line of the conversation, passed to ``on_transcript``.

    Parameters:
        role: Who said it: ``"user"`` or ``"assistant"``.
        content: What was said.
        timestamp: When the turn started.
        interrupted: For an assistant line, whether the user cut it off.
    """

    role: Literal["user", "assistant"]
    content: str
    timestamp: str
    interrupted: bool = False
