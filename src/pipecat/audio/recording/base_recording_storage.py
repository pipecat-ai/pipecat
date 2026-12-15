#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Interface for where an AudioBufferProcessor's recordings are stored."""

import struct
from abc import ABC, abstractmethod


def wav_header(sample_rate: int, num_channels: int, data_size: int) -> bytes:
    """Build the 44-byte header of a 16-bit PCM WAV file.

    Args:
        sample_rate: Sample rate in Hz.
        num_channels: Number of interleaved channels.
        data_size: Size in bytes of the audio that follows the header.

    Returns:
        The header bytes.
    """
    sample_width = 2
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        num_channels,
        sample_rate,
        sample_rate * num_channels * sample_width,
        num_channels * sample_width,
        sample_width * 8,
        b"data",
        data_size,
    )


class BaseRecordingStorage(ABC):
    """Where an AudioBufferProcessor's recordings are stored.

    Given to
    :class:`~pipecat.processors.audio.audio_buffer_processor.AudioBufferProcessor`
    as ``storage``. For each recording, the processor calls :meth:`start`
    before its first audio, :meth:`write` with each chunk in order, and then
    either :meth:`finish` or :meth:`abort`. It never calls two methods at
    once, and :meth:`start` may begin another recording after one ends.

    A storage holds one recording at a time, so each processor needs its own
    instance.
    """

    @abstractmethod
    async def start(self, sample_rate: int, num_channels: int):
        """Begin a new recording.

        Args:
            sample_rate: Sample rate in Hz of the audio :meth:`write` will receive.
            num_channels: Number of channels in that audio, interleaved.
        """
        pass

    @abstractmethod
    async def write(self, audio: bytes):
        """Add the next chunk of audio to the recording.

        Args:
            audio: 16-bit PCM audio in the format given to :meth:`start`.
        """
        pass

    @abstractmethod
    async def finish(self) -> str:
        """Complete the recording and make it available.

        Returns:
            Where the recording was stored, such as a URL.
        """
        pass

    @abstractmethod
    async def abort(self):
        """Discard the recording and release anything held for it.

        Called after another method raised. Must not raise itself.
        """
        pass
