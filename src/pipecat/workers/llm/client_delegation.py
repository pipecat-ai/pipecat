#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Client delegation for speech-to-speech services whose model delegates on its own.

Some speech-to-speech models hand work they can't do themselves to a backend,
and in client mode the app is that backend:
:class:`~pipecat.services.openai.live.llm.OpenAILiveLLMService` and
:class:`~pipecat.services.meta.realtime.llm.MetaRealtimeLLMService` both
report a handoff with an id but no request text. :class:`_ClientDelegations`
runs those handoffs through a
:class:`~pipecat.workers.llm.backend_llm_worker.BackendLLMWorker`: it hands the
backend the conversation's transcript since the previous delegation, takes
delegations one at a time, and passes what the backend produces back to the
service, which delivers it to its model in its API's terms.
"""

import asyncio
import re
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal, cast

from loguru import logger

from pipecat.processors.aggregators.llm_context import LLMStandardMessage
from pipecat.services.llm_service import LLMService
from pipecat.workers.llm.backend_llm_worker import (
    BackendError,
    BackendIdle,
    BackendLLMWorker,
    BackendOutput,
    BackendToolCall,
    _BackendSession,
    _render_transcript_request,
)

#: How long a delegation waits for the session with the backend to open.
BACKEND_ATTACH_TIMEOUT_SECS = 5.0

#: What the model is given when delegated work fails or is abandoned.
DELEGATION_FAILED_TEXT = "The delegated work could not be completed."

#: What the model is given when delegated work ends with nothing to say.
DELEGATION_UNANSWERED_TEXT = "The delegated work finished without an answer."

#: Delivers the backend's text to the model: the delegation it belongs to (or
#: ``None``), the text, and whether the backend wants it heard.
DeliverOutput = Callable[[str | None, str, bool], Awaitable[None]]


@dataclass
class _DelegationInProgress:
    """A delegation the backend is working on.

    Parameters:
        id: The delegation's id, which what is delivered for it names.
        answered: Whether the backend has sent a spoken output for it yet;
            its notes do not count.
        timeout_task: The task that abandons it if the backend takes too long.
    """

    id: str
    answered: bool = False
    timeout_task: asyncio.Task | None = None


class _ClientDelegations:
    """A service's client delegations, run through one backend worker.

    The service feeds in the conversation as transcript fragments with
    :meth:`remember`, attaches to the backend for each session with
    :meth:`attach`, hands each delegation over with :meth:`delegate`, and
    drops the ones in flight with :meth:`abandon` when the session ends. What
    the backend produces reaches the service's ``deliver`` callback, flagged
    with whether the backend wants it heard. A delegation that fails, times
    out or ends with nothing spoken gets a short spoken note, so the model,
    which told the user it was on it, always hears back.

    The backend keeps one conversation, so delegations take it one at a time:
    the next waits until the backend reports it has nothing left to do. The
    function calls the backend makes are pushed in the service's pipeline for
    clients to show.
    """

    def __init__(
        self,
        service: LLMService[Any],
        *,
        backend: BackendLLMWorker | str,
        timeout_secs: float,
        deliver: DeliverOutput,
    ):
        """Initialize the client delegations.

        Args:
            service: The service whose model delegates; it runs the tasks,
                pushes the frames and reports the errors.
            backend: The backend worker, or the name of one registered
                elsewhere.
            timeout_secs: How long a delegation may take before it is
                abandoned.
            deliver: Delivers the backend's text to the model.
        """
        self._service = service
        self._backend_name = backend if isinstance(backend, str) else backend.name
        self._timeout_secs = timeout_secs
        self._deliver = deliver

        # The conversation not yet sent to the backend, and whether the
        # backend has had a delegation before.
        self._transcript_fragments: list[dict[str, str]] = []
        self._delegated_before = False
        self._backend_session: _BackendSession | None = None
        self._backend_session_task: asyncio.Task | None = None
        # Set while the session with the backend is open, so a delegation
        # that starts just after attaching waits for it.
        self._backend_attached = asyncio.Event()
        self._current: _DelegationInProgress | None = None
        self._queued: deque[tuple[str, str]] = deque()

    def remember(self, role: Literal["user", "assistant"], delta: str):
        """Keep a transcript fragment for the next delegation.

        Consecutive fragments from the same speaker are joined as they
        arrive, giving the backend whole utterances to read. Deltas carry
        their own leading spaces, so they concatenate into the original text
        unaltered.

        Args:
            role: Who said it.
            delta: The fragment.
        """
        fragments = self._transcript_fragments
        if fragments and fragments[-1]["role"] == role:
            fragments[-1]["content"] += delta
        elif delta.strip():
            fragments.append({"role": role, "content": delta.lstrip()})

    def forget_transcript(self):
        """Start the next delegation's transcript afresh, as a new conversation's first."""
        self._transcript_fragments.clear()
        self._delegated_before = False

    async def delegate(self, delegation_id: str):
        """Hand a delegation to the backend, or queue it behind the one in progress.

        The backend is handed the conversation since the last delegation and
        works out the request from it. The transcript is taken now, so a
        delegation that waits its turn still reads what prompted it.

        Args:
            delegation_id: The delegation's id.
        """
        request = _render_transcript_request(
            self._take_transcript(), first=not self._delegated_before
        )
        self._delegated_before = True
        if self._current is None:
            await self._start(delegation_id, request)
        else:
            logger.debug(
                f"{self._service}: delegation {delegation_id} waits for the backend to finish"
            )
            self._queued.append((delegation_id, request))

    async def attach(self):
        """Open the session with the backend, if none is open."""
        if self._backend_session_task is None:
            self._backend_session_task = self._service.create_task(
                self._run_backend_session(), "backend_session"
            )

    async def detach(self):
        """Close the session with the backend, which stops its work."""
        if self._backend_session_task is not None:
            await self._service.cancel_task(self._backend_session_task)
            self._backend_session_task = None

    async def abandon(self):
        """Drop the delegation in progress and the ones waiting: the session they belong to is over.

        The backend is detached, which stops its work; the next session
        attaches again.
        """
        self._queued.clear()
        current = self._current
        self._current = None
        if current is not None and current.timeout_task is not None:
            await self._service.cancel_task(current.timeout_task)
            current.timeout_task = None
        await self.detach()

    def _take_transcript(self) -> list[LLMStandardMessage]:
        """Take the conversation recorded since the previous delegation."""
        taken, self._transcript_fragments = self._transcript_fragments, []
        return [
            cast(LLMStandardMessage, {"role": f["role"], "content": f["content"].strip()})
            for f in taken
            if f["content"].strip()
        ]

    async def _run_backend_session(self):
        """Hold the session with the backend, delivering what it produces."""
        service = self._service
        try:
            async with _BackendSession(
                service.pipeline_worker, self._backend_name, timeout_secs=self._timeout_secs
            ) as session:
                self._backend_session = session
                self._backend_attached.set()
                async for event in session:
                    await self._on_backend_event(event)
                if not session.detached:
                    logger.warning(f"{service}: backend '{self._backend_name}' went away")
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"{service}: the session with backend '{self._backend_name}' failed: {e}")
        finally:
            self._backend_attached.clear()
            self._backend_session = None

    async def _on_backend_event(
        self, event: BackendOutput | BackendToolCall | BackendIdle | BackendError
    ):
        current = self._current
        if isinstance(event, BackendToolCall):
            # Reported to clients as ExternalFunctionCall frames.
            await self._service.push_frame(event.to_frame())
        elif isinstance(event, BackendOutput):
            if not event.text:
                return
            if current is not None and event.prefers_spoken:
                current.answered = True
            await self._deliver(current.id if current else None, event.text, event.prefers_spoken)
        elif isinstance(event, BackendError):
            if current is not None:
                logger.warning(f"{self._service}: delegation {current.id} failed: {event.error}")
                await self._deliver(current.id, DELEGATION_FAILED_TEXT, True)
                await self._service.push_error(
                    error_msg=f"Delegation {current.id} failed: {event.error}"
                )
                await self._finish()
        elif isinstance(event, BackendIdle):
            if current is not None:
                if not current.answered:
                    # The model holds the conversation until the delegation
                    # says something, so a run that produced nothing spoken
                    # still gets a word back.
                    logger.warning(
                        f"{self._service}: delegation {current.id} produced no spoken output"
                    )
                    await self._deliver(current.id, DELEGATION_UNANSWERED_TEXT, True)
                await self._finish()

    async def _start(self, delegation_id: str, request: str):
        current = self._current = _DelegationInProgress(id=delegation_id)
        current.timeout_task = self._service.create_task(
            self._timeout(current), f"delegation_timeout:{delegation_id}"
        )
        try:
            async with asyncio.timeout(BACKEND_ATTACH_TIMEOUT_SECS):
                await self._backend_attached.wait()
            session = self._backend_session
            if session is None:
                raise RuntimeError("the backend is not attached")
            await session.send(request)
        except Exception as e:
            logger.warning(f"{self._service}: delegation {delegation_id} failed: {e}")
            await self._deliver(delegation_id, DELEGATION_FAILED_TEXT, True)
            await self._service.push_error(
                error_msg=f"Delegation {delegation_id} failed: {e}", exception=e
            )
            await self._finish()

    async def _finish(self):
        """Close the delegation in progress and start the next one waiting, if any."""
        current = self._current
        self._current = None
        if current is not None and current.timeout_task is not None:
            if current.timeout_task is not asyncio.current_task():
                await self._service.cancel_task(current.timeout_task)
            current.timeout_task = None
        if self._queued:
            delegation_id, request = self._queued.popleft()
            await self._start(delegation_id, request)

    async def _timeout(self, current: _DelegationInProgress):
        await asyncio.sleep(self._timeout_secs)
        if self._current is not current:
            return
        logger.warning(f"{self._service}: delegation {current.id} timed out; abandoning it")
        current.timeout_task = None
        # The backend may still be at work on it. Detaching stops that work, so
        # none of it is reported under a later delegation.
        await self.detach()
        await self.attach()
        await self._deliver(current.id, DELEGATION_FAILED_TEXT, True)
        await self._finish()


# Chinese and Japanese end sentences with full-width marks and write no space
# after them, so those are boundaries on their own.
_CJK_SENTENCE_ENDINGS = "。！？"
_SENTENCE_BOUNDARY = re.compile(rf"(?<=[.!?])\s+|(?<=[{_CJK_SENTENCE_ENDINGS}])\s*|\n+")


def _estimated_tokens(text: str) -> int:
    """Estimate how many tokens a piece of text costs.

    A byte-pair encoding packs about four characters of ASCII into a token.
    Other scripts cost more per character — CJK runs close to one token each —
    so anything outside ASCII is counted whole.
    """
    return (_token_quarters(text) + 3) // 4


def _token_quarters(text: str) -> int:
    """Return a text's cost in quarter-tokens: one for an ASCII character, four for any other."""
    return sum(1 if char.isascii() else 4 for char in text)


def _split_at_token_limit(text: str, token_limit: int) -> tuple[str, str]:
    """Split off the longest prefix of ``text`` that fits ``token_limit``.

    The cut lands on the last space within the limit, so words stay whole.
    """
    budget = token_limit * 4
    end = len(text)
    cost = 0
    for index, char in enumerate(text):
        cost += _token_quarters(char)
        if cost > budget:
            end = max(index, 1)
            break
    space = text.rfind(" ", 0, end)
    if space > 0:
        end = space
    return text[:end].strip(), text[end:].strip()


def _chunk_text(text: str, token_limit: int) -> list[str]:
    """Split text into chunks of at most ``token_limit`` estimated tokens.

    Chunks break on sentence boundaries; a sentence longer than the limit is
    split at a space. A service delivering a long backend output splits it
    with this to fit its API's per-message limit.
    """
    text = text.strip()
    if not text:
        return []
    if _estimated_tokens(text) <= token_limit:
        return [text]

    chunks: list[str] = []
    current = ""

    def flush():
        nonlocal current
        if current:
            chunks.append(current)
            current = ""

    for piece in _SENTENCE_BOUNDARY.split(text):
        piece = piece.strip()
        while _estimated_tokens(piece) > token_limit:
            head, piece = _split_at_token_limit(piece, token_limit)
            flush()
            chunks.append(head)
        if not piece:
            continue
        # Rejoin with the space a Latin sentence break consumed; CJK sentences
        # were never separated by one.
        separator = "" if current.endswith(tuple(_CJK_SENTENCE_ENDINGS)) else " "
        if current and _estimated_tokens(f"{current}{separator}{piece}") > token_limit:
            flush()
        current = f"{current}{separator}{piece}".strip()
    flush()
    return chunks
