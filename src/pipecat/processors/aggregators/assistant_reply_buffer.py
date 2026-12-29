#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Keep a text reply across the delay between generation and playback."""

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InterruptionFrame,
    LLMContextUserTurnFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext, LLMContextMessage
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

if TYPE_CHECKING:
    from pipecat.processors.aggregators.llm_response_universal import AssistantTurnStoppedMessage


@dataclass(frozen=True)
class _InterruptedReply:
    event: "AssistantTurnStoppedMessage"
    parent: LLMContextMessage
    index: int
    prefix: str
    separator: str
    remaining: str


class AssistantReplyBuffer(FrameProcessor):
    """Place the assistant aggregator's reply buffer immediately before TTS.

    For a text LLM, keep at most one response. An application that holds back
    the next answer can resume the interrupted one before releasing any new
    response to this processor.
    """

    def __init__(self, context: LLMContext):
        """Initialize the buffer.

        Args:
            context: The assistant aggregator's conversation.
        """
        super().__init__()
        self._context = context
        # A new response can reach TTS while the previous one is still playing.
        self._playing: tuple[int, _InterruptedReply] | None = None
        self._reset()

    def _reset(self):
        self._response_id: int | None = None
        self._base_size = len(self._context.messages)
        self._parts: list[str] = []
        self._collecting = False
        self._stopped: _InterruptedReply | None = None
        self._transcript = ""
        self._user: LLMContextMessage | None = None

    def _added(self, expected: LLMContextMessage) -> LLMContextMessage | None:
        # The user turn can land before the assistant drains its played words.
        added = self._context.messages[self._base_size :]
        if len(added) > 2 or added.count(expected) != 1:
            return None
        return added[added.index(expected)]

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Track generated text independently of the text released by playback."""
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, LLMFullResponseStartFrame):
                self._reset()
                if not frame.skip_tts:
                    self._response_id = frame.id
                    self._collecting = True
            elif isinstance(frame, LLMTextFrame) and self._collecting:
                if frame.skip_tts or not frame.append_to_context:
                    self._reset()
                else:
                    self._parts.append(frame.text)
            elif isinstance(frame, InterruptionFrame) and self._stopped:
                self._reset()
            elif isinstance(frame, (LLMFullResponseEndFrame, InterruptionFrame)):
                self._collecting = False
            elif isinstance(frame, LLMContextUserTurnFrame) and not frame.speculation:
                user = self._added({"role": "user", "content": frame.text})
                if self._user is not None or user is None:
                    self._reset()
                else:
                    self._user = user
                    self._transcript = frame.text
            elif isinstance(frame, (CancelFrame, EndFrame)):
                self._reset()
        await self.push_frame(frame, direction)

    def _finish(self, response_id: int, message: "AssistantTurnStoppedMessage"):
        prefix = ""
        if self._playing and self._playing[0] == response_id:
            reply = self._playing[1]
            prefix = reply.prefix + reply.separator
            self._playing = None
        if self._response_id != response_id:
            return
        parts = self._parts
        self._parts = []
        self._collecting = False
        self._response_id = None
        if not message.interrupted or not message.content.strip():
            self._reset()
            return
        # Compare complete words, so "six" cannot resume halfway through "sixteen".
        text = "".join(parts).strip()
        tokens = re.finditer(r"\S+", text)
        end = 0
        for word in message.content.split():
            token = next(tokens, None)
            if token is None or token.group() != word:
                return
            end = token.end()
        tail = next(tokens, None)
        prefix += message.content
        parent = self._added({"role": "assistant", "content": prefix})
        if not tail or parent is None:
            return
        message.unspoken = text[tail.start() :]
        self._stopped = _InterruptedReply(
            message, parent, self._base_size, prefix, text[end : tail.start()], message.unspoken
        )

    async def resume(self, message: "AssistantTurnStoppedMessage") -> bool:
        """Speak the rest instead of answering the interrupting transcript.

        Call after the user turn reaches this processor, before passing the
        next LLM response through it. Suppressing that response belongs to the app.

        Args:
            message: The interrupted turn received by on_assistant_turn_stopped.

        Returns:
            Whether playback was requested. A stale turn leaves context alone.
        """
        reply = self._stopped
        if not reply or message is not reply.event or message.unspoken != reply.remaining:
            return False
        messages = self._context.messages
        added = messages[reply.index :]
        if (
            len(added) != 2
            or not any(m is reply.parent for m in added)
            or not any(m is self._user for m in added)
            or self._user != {"role": "user", "content": self._transcript}
            or reply.parent != {"role": "assistant", "content": reply.prefix}
        ):
            return False
        self._stopped = None
        self._context.set_messages([*messages[: reply.index], reply.parent])
        self._user = None
        start = LLMFullResponseStartFrame()
        self._playing = (start.id, reply)
        self._response_id = start.id
        self._parts = [reply.remaining]
        await self.push_frame(start)
        await self.push_frame(LLMTextFrame(reply.remaining))
        await self.push_frame(LLMFullResponseEndFrame())
        return True

    def _extend(self, response_id: int, heard: str) -> bool:
        if not self._playing or self._playing[0] != response_id:
            return False
        reply = self._playing[1]
        messages = self._context.messages
        if (
            len(messages) <= reply.index
            or messages[reply.index] is not reply.parent
            or reply.parent != {"role": "assistant", "content": reply.prefix}
        ):
            return False
        messages[reply.index] = {
            "role": "assistant",
            "content": reply.prefix + reply.separator + heard,
        }
        return True
