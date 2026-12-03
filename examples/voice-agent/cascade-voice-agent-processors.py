#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""A CascadeVoiceAgent with processors of your own in its slots.

Each call leaves a transcript and a recording in ``recordings/``:

- ``CallTranscript``, a processor written here, writes both sides of the
  conversation to ``call_<time>.txt``. It goes in two slots: in ``after_stt``
  it sees the user's transcripts, and in ``after_output`` the words the bot
  spoke.
- ``after_output`` also holds Pipecat's ``AudioBufferProcessor``, which
  records both sides of the call to ``call_<time>.wav``. A slot takes a list,
  and its processors run in order.

The agent places each processor in its slot and keeps its own defaults.

Requirements:

- DEEPGRAM_API_KEY
- CARTESIA_API_KEY
- OPENAI_API_KEY
"""

import datetime
import os
import wave

from dotenv import load_dotenv
from loguru import logger

from pipecat.agents import CascadeProcessors, CascadeServices, CascadeVoiceAgent, FirstTurn
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    Frame,
    InterruptionFrame,
    TranscriptionFrame,
    TTSTextFrame,
)
from pipecat.processors.audio.audio_buffer_processor import AudioBufferProcessor
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.utils.string import TextPartForConcatenation, concatenate_aggregated_text
from pipecat.workers.runner import WorkerRunner

load_dotenv(override=True)

RECORDINGS_DIR = "recordings"


class CallTranscript(FrameProcessor):
    """Writes the conversation to a text file, one line per turn.

    Before the user aggregator it writes the user's final transcripts. After
    the output it writes the words the bot spoke, once the bot stops speaking
    or is interrupted.
    """

    def __init__(self, path: str, **kwargs):
        """Initialize the transcript.

        Args:
            path: The text file to append to.
            **kwargs: Additional arguments passed to ``FrameProcessor``.
        """
        super().__init__(**kwargs)
        self._path = path
        self._bot_words: list[TextPartForConcatenation] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Write the conversation and pass every frame on."""
        await super().process_frame(frame, direction)
        if isinstance(frame, TranscriptionFrame):
            self._write("user", frame.text)
        elif isinstance(frame, TTSTextFrame):
            self._bot_words.append(
                TextPartForConcatenation(
                    frame.text, includes_inter_part_spaces=frame.includes_inter_frame_spaces
                )
            )
        elif isinstance(frame, (BotStoppedSpeakingFrame, InterruptionFrame)) and self._bot_words:
            self._write("bot", concatenate_aggregated_text(self._bot_words))
            self._bot_words = []
        await self.push_frame(frame, direction)

    def _write(self, speaker: str, text: str):
        time = datetime.datetime.now().strftime("%H:%M:%S")
        with open(self._path, "a") as f:
            f.write(f"{time} {speaker}: {text.strip()}\n")


def save_recording(path: str, audio: bytes, sample_rate: int, num_channels: int):
    """Save the call's audio to a WAV file."""
    if not audio:
        return
    with wave.open(path, "wb") as wf:
        wf.setsampwidth(2)
        wf.setnchannels(num_channels)
        wf.setframerate(sample_rate)
        wf.writeframes(audio)
    logger.info(f"Recording saved to {path}")


async def bot(runner_args: RunnerArguments):
    """Main bot entry point compatible with Pipecat Cloud."""
    transport = await create_transport(runner_args)

    os.makedirs(RECORDINGS_DIR, exist_ok=True)
    # Unique per call, so calls running at the same time don't share files.
    call = os.path.join(RECORDINGS_DIR, datetime.datetime.now().strftime("call_%Y%m%d_%H%M%S_%f"))

    recorder = AudioBufferProcessor(auto_start_recording=True)

    @recorder.event_handler("on_audio_data")
    async def on_audio_data(buffer, audio: bytes, sample_rate: int, num_channels: int):
        save_recording(f"{call}.wav", audio, sample_rate, num_channels)

    agent = CascadeVoiceAgent(
        transport=transport,
        services=CascadeServices(
            stt=DeepgramSTTService(api_key=os.environ["DEEPGRAM_API_KEY"]),
            llm=OpenAILLMService(api_key=os.environ["OPENAI_API_KEY"]),
            tts=CartesiaTTSService(
                api_key=os.environ["CARTESIA_API_KEY"],
                settings=CartesiaTTSService.Settings(voice="86e30c1d-714b-4074-a1f2-1cb6b552fb49"),
            ),
        ),
        system_instruction="You are a helpful assistant in a voice conversation. Your responses will be spoken aloud, so avoid emojis, bullet points, or other formatting that can't be spoken. Keep answers brief.",
        first_turn=FirstTurn.llm("Please introduce yourself to the user."),
        processors=CascadeProcessors(
            after_stt=[CallTranscript(f"{call}.txt")],
            after_output=[CallTranscript(f"{call}.txt"), recorder],
        ),
    )

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(agent)
    await runner.run()


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
