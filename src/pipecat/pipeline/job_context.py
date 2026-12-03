#
# Copyright (c) 2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Worker group types for structured concurrent worker execution."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, ClassVar, TypeVar

from pydantic import BaseModel

from pipecat.utils.deprecation import warn_deprecated

if TYPE_CHECKING:
    from pipecat.workers.base_worker import BaseWorker


class JobParams(BaseModel):
    """Configuration for a job sent to a single worker.

    Parameters:
        name: Optional job name, routing the request to the matching
            ``@job(name=...)`` handler on the worker.
        payload: Optional structured data describing the work.
        timeout: Optional timeout in seconds, covering both the wait for
            the worker to become ready and the job itself.
        label: Optional human-readable description of the work, e.g.
            ``"Research: Radiohead"``. A
            :class:`~pipecat.workers.ui.UIWorker` titles
            the client's progress card with it.
        cancellable: Whether an external requester, such as the client UI,
            may ask for the job to be cancelled. Cancellation the worker
            initiates itself (shutdown, timeout, ``cancel_on_error``)
            proceeds either way.
    """

    name: str | None = None
    payload: dict | None = None
    timeout: float | None = None
    label: str | None = None
    cancellable: bool = True


class JobGroupParams(JobParams):
    """Configuration for a job sent to several workers at once.

    Carries every :class:`JobParams` field, which apply to the group as a
    whole, plus how the group reacts to one of its workers failing.

    Parameters:
        cancel_on_error: Whether a worker responding with an error status
            cancels the rest of the group.
    """

    cancel_on_error: bool = True


#: Either params class, so ``resolve_job_params`` hands back what it was asked for.
JobParamsT = TypeVar("JobParamsT", bound=JobParams)


def resolve_job_params(
    params: JobParamsT | None,
    params_class: type[JobParamsT],
    **deprecated,
) -> JobParamsT:
    """Fold the deprecated per-argument job spelling into a params object.

    Dispatch methods accept a params object and, until 2.0.0, the individual
    arguments it replaced. Call this once at the entry point a caller reaches,
    then pass the result down as ``params`` so nothing warns twice.

    .. deprecated:: 1.8.0
        No replacement. Will be removed in 2.0.0, along with the individual
        arguments it exists to absorb.

    Args:
        params: The params object the caller passed, if any.
        params_class: The class to build when only individual arguments came in.
        **deprecated: The individual arguments. Each defaults to None, so a
            non-None value means the caller passed it explicitly.

    Returns:
        The params to dispatch with.

    Raises:
        TypeError: If both ``params`` and individual arguments were passed.
    """
    passed = {key: value for key, value in deprecated.items() if value is not None}
    if not passed:
        return params or params_class()
    if params is not None:
        raise TypeError(f"Pass either `params` or `{'`, `'.join(sorted(passed))}`, not both.")
    warn_deprecated(
        f"`{', '.join(f'{key}=...' for key in sorted(passed))}` is deprecated since 1.8.0 "
        f"and will be removed in 2.0.0. Use `params={params_class.__name__}(...)` instead. "
        "Job dispatch methods take these arguments as fields of the params object.",
        stacklevel=3,
    )
    return params_class(**passed)


class JobStatus(StrEnum):
    """Status of a completed worker.

    Inherits from ``str`` so values compare naturally with plain strings
    and serialize without extra handling.

    Parameters:
        COMPLETED: The worker finished successfully.
        CANCELLED: The worker was cancelled by the requester.
        FAILED: The worker failed due to a logical or business error.
        ERROR: The worker encountered an unexpected runtime error.
    """

    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"
    ERROR = "error"


class JobErrorKind(StrEnum):
    """Why a job or job group failed.

    Parameters:
        TIMEOUT: The job ran past its timeout.
        NOT_READY: A worker wasn't ready within the timeout, so nothing was
            sent. Raised as :class:`JobGroupError`, even by a single-worker job.
        WORKER_ERROR: A worker answered ``error`` or ``failed``, and
            ``cancel_on_error`` is set.
        CANCELLED: The requester cancelled it.
        STOPPED: The requester's worker stopped.
    """

    TIMEOUT = "timeout"
    NOT_READY = "not_ready"
    WORKER_ERROR = "worker_error"
    CANCELLED = "cancelled"
    STOPPED = "stopped"


class JobError(Exception):
    """Raised when a worker is cancelled due to a worker error or timeout.

    Its ``kind`` says why.
    """

    def __init__(self, *args: object, kind: JobErrorKind | None = None):
        """Initialize the error.

        Args:
            *args: The exception's arguments, usually a human-readable reason.
            kind: Why the job failed, when known.
        """
        super().__init__(*args)
        self.kind = kind


class JobGroupError(Exception):
    """Raised when a worker group is cancelled due to a worker error or timeout.

    Its ``kind`` says why.
    """

    def __init__(self, *args: object, kind: JobErrorKind | None = None):
        """Initialize the error.

        Args:
            *args: The exception's arguments, usually a human-readable reason.
            kind: Why the group failed, when known.
        """
        super().__init__(*args)
        self.kind = kind


@dataclass
class JobGroupResponse:
    """Collected results from a completed job group.

    Parameters:
        job_id: The shared job identifier.
        responses: Collected responses keyed by worker name.
    """

    job_id: str
    responses: dict[str, dict]


@dataclass
class JobEvent:
    """An event received from a worker during a single-worker job.

    Parameters:
        type: The event type.
        data: Optional event payload.
    """

    UPDATE: ClassVar[str] = "update"
    STREAM_START: ClassVar[str] = "stream_start"
    STREAM_DATA: ClassVar[str] = "stream_data"
    STREAM_END: ClassVar[str] = "stream_end"

    type: str
    data: dict | None = None


@dataclass
class JobGroupEvent:
    """An event received from a worker during job group execution.

    Parameters:
        type: The event type.
        worker_name: The name of the worker that sent the event.
        data: Optional event payload.
    """

    UPDATE: ClassVar[str] = "update"
    STREAM_START: ClassVar[str] = "stream_start"
    STREAM_DATA: ClassVar[str] = "stream_data"
    STREAM_END: ClassVar[str] = "stream_end"

    type: str
    worker_name: str
    data: dict | None = None


@dataclass
class JobGroup:
    """Tracks a group of workers launched together.

    Parameters:
        job_id: Shared identifier for all workers in this group.
        worker_names: Names of the workers in the group, in dispatch order.
        responses: Collected responses keyed by worker name.
        timeout_task: Optional asyncio worker that cancels the group on timeout.
        cancel_on_error: Whether to cancel the group if a worker errors.
        label: Optional human-readable description of the work, from
            :attr:`JobGroupParams.label`.
        cancellable: Whether an external requester may ask for the group to be
            cancelled, from :attr:`JobGroupParams.cancellable`.
        terminated: Names of the workers that have reached a terminal state,
            whether by responding or by ending their stream.
        event_queue: Optional queue for streaming events to a
            ``JobGroupContext`` async iterator.
    """

    job_id: str
    worker_names: list[str]
    responses: dict[str, dict] = field(default_factory=dict)
    timeout_task: asyncio.Task | None = None
    cancel_on_error: bool = True
    label: str | None = None
    cancellable: bool = True
    terminated: set[str] = field(default_factory=set)
    event_queue: asyncio.Queue | None = field(default=None, repr=False)
    _done: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    _error: str | None = field(default=None, repr=False)
    _error_kind: JobErrorKind = field(default=JobErrorKind.CANCELLED, repr=False)
    # Each worker's terminal status, set by BaseWorker and read by JobContext.status.
    _statuses: dict[str, JobStatus] = field(default_factory=dict, repr=False)

    @property
    def is_done(self) -> bool:
        """Whether the group has completed or failed."""
        return self._done.is_set()

    async def wait(self) -> None:
        """Wait for all workers in the group to respond.

        Raises:
            JobGroupError: If the group failed with a reason, as on error or timeout.
        """
        await self._done.wait()
        if self._error:
            raise JobGroupError(self._error, kind=self._error_kind)

    def complete(self) -> None:
        """Signal that all workers have responded."""
        self._done.set()
        if self.event_queue:
            self.event_queue.put_nowait(None)

    def fail(self, reason: str | None = None, *, kind: JobErrorKind | None = None) -> None:
        """Signal that the group was cancelled.

        Args:
            reason: Human-readable reason for the failure. Without one,
                :meth:`wait` returns normally.
            kind: Why the group failed. Defaults to ``cancelled``.
        """
        self._error = reason
        self._error_kind = kind or JobErrorKind.CANCELLED
        self._done.set()
        if self.event_queue:
            self.event_queue.put_nowait(None)


class JobGroupContext:
    """Async context manager and iterator for structured job group execution.

    Sends job requests on enter, waits for all responses on exit.
    Supports ``async for`` to receive intermediate events (updates
    and streaming data) from workers while waiting for completion,
    and ``send_input()`` to send the workers input while they run.

    On normal completion, results are available via ``responses``.
    On worker error (with ``cancel_on_error=True``) or timeout, raises
    ``JobGroupError``, whose ``kind`` says which. If the ``async with``
    block raises, remaining jobs are cancelled.

    Example::

        async with self.job_group(
            "w1", "w2", params=JobGroupParams(payload=data)
        ) as tg:
            async for event in tg:
                print(f"{event.worker_name} [{event.type}]: {event.data}")

        for name, result in tg.responses.items():
            print(name, result)
    """

    def __init__(
        self,
        worker: BaseWorker,
        worker_names: tuple[str, ...],
        *,
        params: JobGroupParams | None = None,
    ):
        """Initialize the JobGroupContext.

        Args:
            worker: The parent `BaseWorker` that owns this job group.
            worker_names: Names of the workers to send the job to.
            params: How to run the group. Defaults to
                :class:`JobGroupParams` defaults.
        """
        self._worker = worker
        self._worker_names = worker_names
        self._params = params or JobGroupParams()
        self._group: JobGroup | None = None

    @property
    def job_id(self) -> str:
        """The shared job identifier for this group."""
        if not self._group:
            raise RuntimeError("Job group has not been started")
        return self._group.job_id

    @property
    def responses(self) -> dict[str, dict]:
        """Collected responses keyed by worker name."""
        if not self._group:
            raise RuntimeError("Job group has not been started")
        return self._group.responses

    async def send_input(self, data: dict | None = None, *, worker_name: str | None = None) -> None:
        """Send input to the group's workers while they run their jobs.

        Each worker receives it in ``on_job_input`` once its job's handler has
        started, while the job is active.

        Args:
            data: Optional input data.
            worker_name: Send to this worker only. Defaults to every worker.

        Raises:
            RuntimeError: If the group has not been started.
            ValueError: If ``worker_name`` is not a worker of the group.
        """
        if not self._group:
            raise RuntimeError("Job group has not been started")
        if worker_name is not None and worker_name not in self._group.worker_names:
            raise ValueError(f"Worker '{worker_name}' is not in job group '{self.job_id}'")
        for name in [worker_name] if worker_name is not None else self._group.worker_names:
            await self._worker.send_job_input(self.job_id, name, data)

    async def cancel(self, reason: str | None = None) -> None:
        """Cancel the group's jobs.

        If the group is still running, leaving the ``async with`` block then
        raises :class:`JobGroupError` with the kind ``cancelled``.

        Args:
            reason: Why the jobs are cancelled. Defaults to ``"cancelled"``.

        Raises:
            RuntimeError: If the group has not been started.
        """
        await self._worker.cancel_job_group(self.job_id, reason=reason or "cancelled")

    def __aiter__(self):
        return self

    async def __anext__(self) -> JobGroupEvent:
        if not self._group or not self._group.event_queue:
            raise StopAsyncIteration
        event = await self._group.event_queue.get()
        if event is None:
            raise StopAsyncIteration
        return event

    async def __aenter__(self) -> JobGroupContext:
        self._group = await self._worker.create_job_group_and_request_job(
            list(self._worker_names),
            params=self._params,
        )
        self._group.event_queue = asyncio.Queue()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> bool:
        if exc_type is not None:
            if self._group and self._group.job_id in self._worker.job_groups:
                # Shield the cleanup so it completes even if the
                # surrounding worker is being cancelled (e.g. tool
                # interruption).
                await asyncio.shield(
                    self._worker.cancel_job_group(
                        self._group.job_id, reason="context exited with error"
                    )
                )
            return False

        assert self._group is not None
        await self._group.wait()
        return False


class JobContext:
    """Async context manager and iterator for a single-worker job.

    Sends a job request on enter, waits for the response on exit.
    Supports ``async for`` to receive intermediate events (updates
    and streaming data) from the worker while waiting for completion,
    and ``send_input()`` to send the worker input while it runs.

    On normal completion, the result is available via ``response``.
    On worker error or timeout, raises ``JobError``, whose ``kind`` says
    which. If the ``async with`` block raises, the job is cancelled.

    Example::

        async with self.job("worker", params=JobParams(payload=data)) as t:
            async for event in t:
                print(f"[{event.type}]: {event.data}")

        print(t.response)
    """

    def __init__(
        self,
        worker: BaseWorker,
        worker_name: str,
        *,
        params: JobParams | None = None,
    ):
        """Initialize the JobContext.

        Args:
            worker: The parent `BaseWorker` that owns this job.
            worker_name: Name of the worker to send the job to.
            params: How to run the job. Defaults to :class:`JobParams`
                defaults.
        """
        self._worker = worker
        self._worker_name = worker_name
        self._params = params or JobParams()
        self._group: JobGroup | None = None

    @property
    def job_id(self) -> str:
        """The job identifier."""
        if not self._group:
            raise RuntimeError("Job has not been started")
        return self._group.job_id

    @property
    def response(self) -> dict:
        """The worker's response payload."""
        if not self._group:
            raise RuntimeError("Job has not been started")
        return self._group.responses.get(self._worker_name, {})

    @property
    def status(self) -> JobStatus | None:
        """The status the worker answered with, or ``None`` if it hasn't.

        A worker that ends its stream answers ``completed``. A job the
        requester cancelled, or that timed out, gets no answer, so after a
        normal exit from the block ``None`` means it was cancelled without a
        reason, and ``cancelled`` that the worker cancelled it.
        """
        if not self._group:
            raise RuntimeError("Job has not been started")
        return self._group._statuses.get(self._worker_name)

    async def send_input(self, data: dict | None = None) -> None:
        """Send input to the worker while it runs the job.

        The worker receives it in ``on_job_input`` once the job's handler has
        started, while the job is active.

        Args:
            data: Optional input data.

        Raises:
            RuntimeError: If the job has not been started.
        """
        await self._worker.send_job_input(self.job_id, self._worker_name, data)

    async def cancel(self, reason: str | None = None) -> None:
        """Cancel the job.

        If the job is still running, leaving the ``async with`` block then
        raises :class:`JobError` with the kind ``cancelled``.

        Args:
            reason: Why the job is cancelled. Defaults to ``"cancelled"``.

        Raises:
            RuntimeError: If the job has not been started.
        """
        await self._worker.cancel_job_group(self.job_id, reason=reason or "cancelled")

    def __aiter__(self):
        return self

    async def __anext__(self) -> JobEvent:
        if not self._group or not self._group.event_queue:
            raise StopAsyncIteration
        event = await self._group.event_queue.get()
        if event is None:
            raise StopAsyncIteration
        return JobEvent(type=event.type, data=event.data)

    async def __aenter__(self) -> JobContext:
        self._group = await self._worker.create_job_group_and_request_job(
            [self._worker_name],
            params=JobGroupParams(**self._params.model_dump()),
        )
        self._group.event_queue = asyncio.Queue()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> bool:
        if exc_type is not None:
            if self._group and self._group.job_id in self._worker.job_groups:
                # Shield the cleanup so it completes even if the
                # surrounding worker is being cancelled (e.g. tool
                # interruption).
                await asyncio.shield(
                    self._worker.cancel_job_group(
                        self._group.job_id, reason="context exited with error"
                    )
                )
            return False

        assert self._group is not None
        try:
            await self._group.wait()
        except JobGroupError as e:
            raise JobError(str(e), kind=e.kind) from e
        return False
