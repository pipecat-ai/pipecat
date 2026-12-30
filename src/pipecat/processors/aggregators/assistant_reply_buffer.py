#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Keep a text reply across the delay between generation and playback."""

import re
from dataclasses import dataclass, replace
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
    parent_content: str
    separator: str
    remaining: str


def _remainder(text: str, heard: str) -> tuple[str, str]:
    """Keep the original separator and tail only after complete matching words."""
    tokens = re.finditer(r"\S+", text)
    end = 0
    for word in heard.split():
        token = next(tokens, None)
        if token is None or token.group() != word:
            return " ", ""
        end = token.end()
    tail = next(tokens, None)
    if not tail:
        return " ", ""
    return text[end : tail.start()], text[tail.start() :]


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

    def _finish(
        self, response_id: int, message: "AssistantTurnStoppedMessage", context_content: str
    ):
        reply = None
        if self._playing and self._playing[0] == response_id:
            reply = self._playing[1]
            self._playing = None
        if self._response_id != response_id:
            return
        parts = self._parts
        self._parts = []
        self._collecting = False
        self._response_id = None
        if not message.interrupted:
            self._reset()
            return
        if reply:
            # Each flush already advanced playback. An interruption before the
            # first word leaves the same remainder under the new stop event.
            if reply.remaining:
                message.unspoken = reply.remaining
                self._stopped = replace(reply, event=message)
            return
        if not message.content.strip():
            return
        separator, remaining = _remainder("".join(parts).strip(), message.content)
        # The stored message may include a turn marker absent from spoken text.
        parent = self._added({"role": "assistant", "content": context_content})
        if not remaining or parent is None:
            return
        message.unspoken = remaining
        self._stopped = _InterruptedReply(
            message, parent, self._base_size, context_content, separator, remaining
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
            or reply.parent != {"role": "assistant", "content": reply.parent_content}
        ):
            return False
        self._stopped = None
        self._context.set_messages([*messages[: reply.index], reply.parent])
        self._user = None
        start = LLMFullResponseStartFrame()
        self._playing = (start.id, reply)
        self._response_id = start.id
        await self.push_frame(start)
        await self.push_frame(LLMTextFrame(reply.remaining))
        await self.push_frame(LLMFullResponseEndFrame())
        return True

    def _extend(self, response_id: int, heard: str) -> bool:
        if not self._playing or self._playing[0] != response_id:
            # The aggregator is about to append a previous turn that was still
            # playing when generation began. Never skip intervening context.
            if (
                self._response_id is not None
                and response_id != self._response_id
                and len(self._context.messages) == self._base_size
            ):
                self._base_size += 1
            return False
        reply = self._playing[1]
        messages = self._context.messages
        if (
            len(messages) <= reply.index
            or messages[reply.index] is not reply.parent
            or reply.parent != {"role": "assistant", "content": reply.parent_content}
        ):
            self._playing = None
            return False
        content = reply.parent_content + reply.separator + heard
        parent: LLMContextMessage = {"role": "assistant", "content": content}
        messages[reply.index] = parent
        separator, remaining = _remainder(reply.remaining, heard)
        self._playing = (
            response_id,
            replace(
                reply,
                parent=parent,
                parent_content=content,
                separator=separator,
                remaining=remaining,
            ),
        )
        return True
