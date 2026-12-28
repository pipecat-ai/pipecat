#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Realtime patches: changes to an LLM context that a realtime LLM service has already handled."""

from __future__ import annotations

from dataclasses import dataclass, field

from pipecat.processors.aggregators.llm_context import LLMContextMessage
from pipecat.utils.utils import obj_id


@dataclass
class LLMContextRealtimePatchInsertion:
    """Messages an :class:`LLMContextRealtimePatch` inserts into a message list, and where.

    Parameters:
        after: The message the new messages follow, which the patch keeps.
            None puts the new messages at the start of the list.
        messages: The messages to insert, in order.
    """

    after: LLMContextMessage | None
    messages: list[LLMContextMessage]


@dataclass
class LLMContextRealtimePatch:
    """A context change to apply after a realtime LLM service has already handled it.

    A patch describes a change without making it, so that it can be applied
    on top of any intervening changes to the context.

    Patches are used today for context edits in realtime services, where the
    provider keeps its own internal copy of the conversation. They let
    Pipecat's copy of the conversation "catch up" later while keeping a paper
    trail of how far it's caught up (for realtime services' bookkeeping).

    A patch refers to the context's messages by object, so it applies to a
    list that holds those same objects.

    Parameters:
        removals: The messages to remove.
        insertions: The messages to insert, one group for each place in the
            list that gains messages.
        appends: The messages to add at the end, after any messages the list
            gains before the patch is applied.
    """

    removals: list[LLMContextMessage] = field(default_factory=list)
    insertions: list[LLMContextRealtimePatchInsertion] = field(default_factory=list)
    appends: list[LLMContextMessage] = field(default_factory=list)
    # Identifies the patch in the record a context keeps of the patches it has
    # applied.
    id: int = field(default_factory=obj_id, init=False, compare=False)

    @classmethod
    def from_diff(
        cls, messages: list[LLMContextMessage], new_messages: list[LLMContextMessage]
    ) -> LLMContextRealtimePatch:
        """Work out the patch that turns one message list into another.

        The patch keeps a message when both lists hold it and the kept
        messages come in the same order in both. It keeps as many messages
        as it can, removes the other messages of ``messages``, and inserts
        the other messages of ``new_messages``, each group after the kept
        message it follows.

        A message of ``new_messages`` stands for the message of ``messages``
        that is the same object. An app can also build its new list from
        copies: a message that is in only one of the lists stands for an
        equal message that is in only the other.

        Comparing a list with itself can't show a message that code changed
        in place. To catch that change, give the code a deep copy of the
        messages to work on: a changed copy differs from its original, so
        the patch removes the original and inserts the copy.

        Args:
            messages: The messages as they are. This method leaves them
                unchanged.
            new_messages: The messages as they should be.

        Returns:
            The patch that :meth:`apply` makes to ``messages``.
        """
        kept = _pair_kept_messages(messages, new_messages)
        kept_indices = {index for index, _ in kept}
        kept_by_new_index = {new_index: index for index, new_index in kept}

        removals = [message for index, message in enumerate(messages) if index not in kept_indices]

        insertions: list[LLMContextRealtimePatchInsertion] = []
        after: LLMContextMessage | None = None
        group: list[LLMContextMessage] = []
        for new_index, new_message in enumerate(new_messages):
            if new_index not in kept_by_new_index:
                group.append(new_message)
                continue
            if group:
                insertions.append(LLMContextRealtimePatchInsertion(after=after, messages=group))
                group = []
            after = messages[kept_by_new_index[new_index]]
        if group:
            insertions.append(LLMContextRealtimePatchInsertion(after=after, messages=group))

        return cls(removals=removals, insertions=insertions)

    def apply(self, messages: list[LLMContextMessage]):
        """Make the patch's removals, insertions and appends in a message list, in place.

        Messages the list gained after :meth:`from_diff` ran stay where they
        are. If the list lost a message after that, this method skips the
        message's removal, and puts the messages that were to follow it at
        the end of the list.

        To patch an ``LLMContext``, call its ``apply_realtime_patch()``, which
        also records that the context has applied the patch.

        Args:
            messages: The list to patch.
        """
        for message in self.removals:
            index = _index_of(messages, message)
            if index is not None:
                del messages[index]

        # Insert the groups last to first. A patch can insert a message object
        # ahead of where the list already keeps that object, and a group that
        # follows the kept one has to find it before the earlier one exists.
        for insertion in reversed(self.insertions):
            if insertion.after is None:
                index = 0
            else:
                after_index = _index_of(messages, insertion.after)
                index = len(messages) if after_index is None else after_index + 1
            messages[index:index] = insertion.messages

        messages.extend(self.appends)


def _index_of(messages: list[LLMContextMessage], message: LLMContextMessage) -> int | None:
    """Find a message object in a list. Equal messages that are other objects don't count."""
    for index, candidate in enumerate(messages):
        if candidate is message:
            return index
    return None


def _pair_kept_messages(
    messages: list[LLMContextMessage], new_messages: list[LLMContextMessage]
) -> list[tuple[int, int]]:
    """Pair the messages a patch from one list to another keeps.

    The pairs are a longest common subsequence of the two lists: the most
    messages the lists hold in the same order.

    Args:
        messages: The messages as they are.
        new_messages: The messages as they should be.

    Returns:
        The pairs, in order. Each is the index of a message in ``messages``
        and the index of the message in ``new_messages`` that stands for it.
    """
    ids = {id(message) for message in messages}
    new_ids = {id(message) for message in new_messages}

    def paired(index: int, new_index: int) -> bool:
        message = messages[index]
        new_message = new_messages[new_index]
        if message is new_message:
            return True
        # An object that is in both lists stands only for itself: paired with
        # an equal message, it would stay where it is and also be inserted
        # where the new list has it.
        if id(message) in new_ids or id(new_message) in ids:
            return False
        return message == new_message

    # The two lists of a patch mostly agree at both ends. Pairing those
    # messages directly leaves the table below only the part that changed.
    start = 0
    while start < len(messages) and start < len(new_messages) and paired(start, start):
        start += 1
    end = len(messages)
    new_end = len(new_messages)
    while end > start and new_end > start and paired(end - 1, new_end - 1):
        end -= 1
        new_end -= 1

    # lengths[i][j] is how many pairs the rest of each list can make, from
    # row i of `messages` and column j of `new_messages` on.
    rows = end - start
    columns = new_end - start
    lengths = [[0] * (columns + 1) for _ in range(rows + 1)]
    for i in reversed(range(rows)):
        for j in reversed(range(columns)):
            if paired(start + i, start + j):
                lengths[i][j] = lengths[i + 1][j + 1] + 1
            else:
                lengths[i][j] = max(lengths[i + 1][j], lengths[i][j + 1])

    pairs = [(index, index) for index in range(start)]
    i = j = 0
    while i < rows and j < columns:
        if paired(start + i, start + j):
            pairs.append((start + i, start + j))
            i += 1
            j += 1
        elif lengths[i + 1][j] >= lengths[i][j + 1]:
            i += 1
        else:
            j += 1
    pairs.extend((end + offset, new_end + offset) for offset in range(len(messages) - end))
    return pairs
