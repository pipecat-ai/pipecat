#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""The speaker tags an LLM writes when a TTS service voices several speakers.

A TTS service that voices several speakers declares their names, in order, and
the LLM is taught to open each line with the tag of the speaker who says it,
the speaker's place in that order::

    <s0>Did you see the game last night?<s1>I did.

The TTS service reads each tag out of the text it speaks and shows clients,
and carries the speaker on its frames instead, by name and number. The
assistant aggregator writes the tags back into the context, where the LLM
reads them.
"""

import re
from collections.abc import Sequence

from pipecat.frames.frames import TranscriptionSpeaker

#: A speaker tag: the speaker's place in the TTS service's speakers, from 0, and
#: a slash for a closing tag, which is read and ignored.
SPEAKER_TAG = re.compile(r"<(/?)s(\d+)>")


def tts_speaker(names: Sequence[str], index: int) -> TranscriptionSpeaker:
    """Return the speaker at a place in a TTS service's speakers.

    Args:
        names: The speakers' names, in the order the TTS service declares them.
        index: The speaker's place, from 0, as their tag counts.

    Returns:
        The speaker, by name and by number, which counts from 1.
    """
    return TranscriptionSpeaker(label=names[index], number=index + 1)


def speaker_index(speaker: TranscriptionSpeaker) -> int:
    """Return a TTS speaker's place in the service's speakers, as their tag counts.

    Args:
        speaker: One of a TTS service's speakers.

    Returns:
        The speaker's place, from 0.
    """
    return speaker.number - 1


def speaker_tag(index: int) -> str:
    """Return the tag that has the speaker at ``index`` say the text that follows.

    Args:
        index: The speaker's place in the TTS service's speakers, from 0.

    Returns:
        The tag, such as ``<s0>``.
    """
    return f"<s{index}>"


def speaker_instructions(names: Sequence[str]) -> str:
    """Return the system-instruction text that teaches an LLM the speaker tags.

    Args:
        names: The speakers' names, in the order the TTS service declares them.

    Returns:
        The instruction text.
    """
    tags = ", ".join(f"{speaker_tag(i)} for {name}" for i, name in enumerate(names))
    example = speaker_tag(0) + "Did you see the game last night?"
    if len(names) > 1:
        example += speaker_tag(1) + "I did, what a finish."
    return (
        "Your text is spoken aloud by several voices. Open every line with the tag of "
        f"the person who says it: {tags}. A tag holds until the next one, so write no "
        "closing tags, and write nothing outside the lines: no names, titles or stage "
        f"directions. Example: {example}"
    )
