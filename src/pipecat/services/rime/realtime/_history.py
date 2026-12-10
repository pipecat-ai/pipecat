#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Prism history writes."""

import asyncio

from rimelabs_sdk import RimeInputError
from rimelabs_sdk import realtime as r


class PrismHistoryUpdateError(RuntimeError):
    """A rejected, partially applied, or uncertain history write.

    Attributes:
        status: ``"rejected"`` when nothing was written, ``"partial"`` when some
            items were written, or ``"uncertain"`` when the outcome is unknown.
        recoverable: Whether the conversation can continue.
    """

    def __init__(self, status: str):
        """Describe a write without exposing conversation text in its message."""
        super().__init__(f"Prism history update {status}")
        self.status = status
        self.recoverable = status != "uncertain"


class History:
    """Write to one Prism conversation's history.

    Writes are serialized with tool result submission through :attr:`lock`.
    """

    def __init__(self, session: r.RealtimeSession):
        """Bind the history to its conversation."""
        self.session = session
        self.lock = asyncio.Lock()

    async def append(self, items: list[r.HistoryItem]) -> None:
        """Write items to the end of the provider history, in order."""
        async with self.lock:
            writes = 0
            try:
                for item in items:
                    await self.session.create_item(item)
                    writes += 1
            except Exception as error:
                raise _update_error(error, partial=bool(writes)) from error

    async def insert(self, item: r.HistoryItem, previous_item_id: str) -> None:
        """Write an item after another one, or first in the history after ``"root"``."""
        async with self.lock:
            try:
                await self.session.create_item(item, previous_item_id=previous_item_id)
            except Exception as error:
                raise _update_error(error) from error

    async def delete(self, item_id: str) -> None:
        """Remove an item from the provider history. A call's result goes with its call."""
        async with self.lock:
            try:
                await self.session.delete_item(item_id)
            except Exception as error:
                raise _update_error(error) from error


def _update_error(error: Exception, *, partial: bool = False) -> PrismHistoryUpdateError:
    """Describe a failed write by whether Prism refused it and how much it wrote."""
    known = isinstance(error, (ValueError, TypeError, RimeInputError)) or (
        isinstance(error, r.RimeRealtimeError) and error.fault.scope == "event"
    )
    return PrismHistoryUpdateError(("partial" if partial else "rejected") if known else "uncertain")
