#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Node types that hand work to the agent's workers, and hear what comes back.

A :class:`WorkerNode` hands a job to another Pipecat worker on the same bus
(:meth:`BaseWorker.job <pipecat.workers.base_worker.BaseWorker.job>`) and
moves straight on. What comes back of it reaches the conversation one way:

- by the :class:`JobWait` or :class:`JobAggregator` holding the job, if the
  call reached one while the job ran;
- else by the worker node's ``later`` exit for how the job ended;
- or, if that exit isn't taken, in a message to the LLM, unless the agent's
  own code stopped the job or ``tell_bot`` is off. The message runs the LLM
  as a function's result does: held while the bot speaks, owed while the
  user speaks. While :attr:`~pipecat.flows.FlowManager.settling`, it runs
  no LLM of its own and rides the run the call's result or the waiting move
  brings; a result that brings none, as with
  :data:`~pipecat.flows.NO_RESPONSE` or a None result, leaves it for the
  next run.

Exits taken for jobs, a worker node's or a wait's, save two keys in state:

- ``job_notes``: what came of the exit's own jobs, a line each.
- ``jobs``: one dict for the whole call, by worker node name, of the latest
  job each handed out that such an exit carried: its ``status``
  (``completed``, ``failed``, ``cancelled``, or ``running`` if a wait's exit
  carried it before it was back), the worker's ``response``, and the
  ``error``. Every such exit saves the same dict, so exits saved in any order
  keep each other's records, and a record only moves forward. An exit's
  records are taken out again if Flows doesn't take the exit.

The exit's result, a dict of the two keys, is what an ``on_exit_dropped``
handler is handed and what a ``save_as`` keeps. If Flows accepts the exit and
then drops it, what it saved stays saved, and what it would have told the LLM
is added to the context, without an LLM run of its own, for the next run; a
node entered in its place that resets the context may drop it.

Jobs are followed until the flow manager's worker pipeline finishes. From
then on no job is handed out, and nothing a job does moves the call or is
told. A worker stopped before then, as when a runner is cancelled whole,
answers its jobs cancelled.
"""

import asyncio
import contextlib
import contextvars
import itertools
import json
import weakref
from collections.abc import Coroutine, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any, ClassVar, Literal

from loguru import logger
from pydantic import Field

from pipecat.flows import FlowManager, FlowNode, NodeEntered
from pipecat.flows.graph.node import (
    _PROMPTS,
    _ROLE,
    Node,
    NodeDeclarationError,
    NodeDisplay,
    NodeSettings,
    function,
    on_enter,
    on_leave,
    outcome,
    setting,
)
from pipecat.flows.graph.state import _Access, _access, _path
from pipecat.frames.frames import Frame, LLMMessagesAppendFrame
from pipecat.pipeline.job_context import (
    JobContext,
    JobError,
    JobErrorKind,
    JobGroupError,
    JobParams,
    JobStatus,
)
from pipecat.processors.frame_processor import FrameDirection

# What exits taken for jobs save.
_CAME = {
    "jobs": "The latest result and status of each worker job.",
    "job_notes": "A summary of the jobs for the next reply.",
}

# The worker node's exit for how its job ended.
_EXITS = {"completed": "complete", "failed": "failed", "cancelled": "cancelled"}

_BACK = (
    "Work handed off earlier in the call came back. Use it where it helps the caller, and carry "
    "on with what you were doing:\n{notes}"
)

_WAITING = (
    "Something is being looked up for the caller. Tell them it will be a moment and keep them "
    "company, without guessing at the answer. If they would rather not wait, call stop_waiting."
)

# Text with no "{{", for text sent as written, with no state filled in.
_AS_WRITTEN = r"^(?:[^{]|\{[^{])*\{?$"

_Status = Literal["running", "completed", "failed", "cancelled"]

# An exit taken for jobs that Flows may drop: its name, its result, and what to tell then.
_Dropping = tuple[str, Any, str]


@dataclass(eq=False)
class _Job:
    """A job a worker node handed out, and how it stands."""

    kind: type["WorkerNode"]
    node: FlowNode
    label: str
    tell: bool
    order: int = 0
    status: _Status = "running"
    response: dict[str, Any] | None = None
    error: str | None = None
    context: JobContext | None = None
    # Why the agent's code or a wait stopped it, once one has.
    stopping: str | None = None
    # Ended as the session did: never routed.
    stopped: bool = False
    # The wait or aggregator that says what came of it, while one does.
    held_by: "_Wait | _Gather | None" = None
    # What came of it has reached the conversation, or never will.
    delivered: bool = False
    # An exit is being taken for it: a wait reached meanwhile neither holds nor says it.
    moving: bool = False

    @property
    def done(self) -> bool:
        return self.status != "running"


@dataclass(eq=False)
class _Wait:
    """One entry into a JobWait while it waits: the jobs it holds, until it decides."""

    node: FlowNode
    first: bool
    cancel_unfinished: bool
    # Running as the call arrived, and so waited for.
    waited: list[_Job]
    # Over and undelivered as the call arrived: said, but not waited for.
    kept: list[_Job]
    came_back: list[_Job] = field(default_factory=list)
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    decided: bool = False
    task: asyncio.Task | None = None

    @property
    def satisfied(self) -> bool:
        done = [job.done for job in self.waited]
        return any(done) if self.first else all(done)


@dataclass(eq=False)
class _Gather:
    """One entry into a JobAggregator: what came back of its jobs and isn't told yet."""

    window: float
    jobs: list[_Job]
    back: list[_Job] = field(default_factory=list)
    over: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task | None = None


def _notes(jobs: Sequence[_Job]) -> str:
    """What came of each job, a line each, as a prompt reads ``job_notes``."""
    lines = []
    for job in jobs:
        if job.status == "completed":
            said = json.dumps(job.response or {}, ensure_ascii=False, default=str)
        elif job.status == "failed":
            said = f"it failed ({job.error})"
        elif job.status == "cancelled":
            said = "stopped before it answered"
        else:
            said = "not back yet"
        lines.append(f"{job.label}: {said}")
    return "\n".join(lines) or "Nothing came back."


# How far a record has come: its job's hand-out order, then whether the job is over.
_Rank = tuple[int, bool]


class _Saved:
    """``jobs`` as exits taken for jobs save it: one dict for a manager's whole call.

    Of each worker node it holds the furthest record of the exits Flows took
    and the exits being taken, starting from state's ``jobs`` as the tracker
    started. Records are fresh dicts, never changed in place.
    """

    def __init__(self, kept: Any):
        self.jobs: dict[str, Any] = dict(kept) if isinstance(kept, Mapping) else {}
        # By worker node name: the furthest record of an exit Flows took.
        self._kept: dict[str, tuple[_Rank, Any]] = {
            name: ((-1, True), record) for name, record in self.jobs.items()
        }
        # The records of each exit being taken, by its ``add`` key, then worker node name.
        self._taking: dict[int, dict[str, tuple[_Rank, Any]]] = {}
        self._count = itertools.count()

    def add(self, jobs: Sequence[_Job]) -> int:
        """Add the records of an exit's jobs as it is taken; the key to settle them by."""
        key = next(self._count)
        records = self._taking[key] = {}
        for job in jobs:
            rank = (job.order, job.done)
            name = job.node.name
            if name not in records or rank > records[name][0]:
                record = {"status": job.status, "response": job.response, "error": job.error}
                records[name] = (rank, record)
        self._show(records)
        return key

    def settle(self, key: int, saved: bool) -> None:
        """Keep the records an exit added if Flows may have saved it; else take them out."""
        records = self._taking.pop(key, {})
        if saved:
            for name, (rank, record) in records.items():
                if name not in self._kept or rank > self._kept[name][0]:
                    self._kept[name] = (rank, record)
        self._show(records)

    def _show(self, names: Iterable[str]) -> None:
        """Have ``jobs`` hold the furthest record of each of ``names``, or none."""
        for name in names:
            records = [self._kept[name]] if name in self._kept else []
            records += [taking[name] for taking in self._taking.values() if name in taking]
            if records:
                self.jobs[name] = max(records, key=lambda ranked: ranked[0])[1]
            else:
                self.jobs.pop(name, None)


def _message(content: str, *, run_llm: bool) -> LLMMessagesAppendFrame:
    frame = LLMMessagesAppendFrame(messages=[{"role": _ROLE, "content": content}], run_llm=run_llm)
    # It has to land, even if an interruption comes while it is queued.
    frame.interruptible = False
    return frame


class _Jobs:
    """The jobs one FlowManager's worker nodes handed out, and how each reaches the conversation.

    A job's route is decided once, as it ends: by the node holding it, by its
    worker node's exit, or told. Nothing a hook calls here waits on a worker.
    """

    def __init__(self, flow_manager: FlowManager):
        # Weak, since the manager is the key this is kept under.
        self._manager = weakref.ref(flow_manager)
        self._jobs: list[_Job] = []
        self._waits: dict[FlowNode, _Wait] = {}
        # Waiters and windows, which closing stops.
        self._tasks: set[asyncio.Task] = set()
        # Exits taken for jobs, by node: the name, the result they were taken with, and
        # what to tell if Flows drops the move. Flows holds an exit's node until it
        # makes or drops the move, so an entry goes once its node does.
        self._dropping: weakref.WeakKeyDictionary[FlowNode, list[_Dropping]] = (
            weakref.WeakKeyDictionary()
        )
        # Jobs told with the next node's prompt.
        self._riding: list[_Job] = []
        self._saved = _Saved(flow_manager.state.get("jobs"))
        self._handed_out = itertools.count()
        self.closed = False
        flow_manager.add_event_handler("on_exit_dropped", self._exit_dropped)
        flow_manager.add_event_handler("on_node_entered", self._node_entered)
        flow_manager.worker.event_handler("on_pipeline_finished")(self._close)

    def dispatch(
        self, kind: type["WorkerNode"], node: FlowNode, settings: "WorkerNode.Settings"
    ) -> None:
        flow_manager = self._manager()
        if flow_manager is None or self.closed:
            return
        payload = kind.payload(flow_manager, settings)
        job = _Job(
            kind, node, kind.display.title or node.name, settings.tell_bot, next(self._handed_out)
        )
        params = JobParams(
            name=kind.job, payload=payload, timeout=settings.timeout_secs, label=job.label
        )
        self._jobs = [kept for kept in self._jobs if not (kept.done and kept.delivered)]
        self._jobs.append(job)
        self._start(self._run(job, params), f"{kind.type}_job")

    async def cancel(self, kind: type["WorkerNode"], reason: str | None) -> bool:
        if self.closed:
            return False
        stopping = [job for job in self._running(kind) if job.stopping is None]
        for job in stopping:
            self._stop(job, reason or "cancelled")
            job.status, job.moving = "cancelled", True
        # Routed in a task, so cancelling the caller leaves no job marked and unrouted; in a
        # copy of the caller's context, so exits are taken as the caller's, in its entry if any.
        routing = self._start(
            self._cancelled(stopping), "job_cancelled", context=contextvars.copy_context()
        )
        if routing is not None:
            await asyncio.shield(routing)
        return bool(stopping)

    async def _cancelled(self, stopping: list[_Job]) -> None:
        """Route the jobs :meth:`cancel` marked cancelled, and decide a wait they satisfy."""
        for job in stopping:
            job.moving, wait = False, job.held_by
            await self._route(job)
            if isinstance(wait, _Wait) and wait.satisfied and not wait.decided and not self.closed:
                # Decided here, not by its waiter, so its exit is taken in the caller's context.
                await self._decide(wait, in_time=True)

    async def steer(self, kind: type["WorkerNode"], change: str) -> bool:
        sent = [
            (job, job.context)
            for job in self._running(kind)
            if job.context is not None and job.stopping is None and job.kind.steerable
        ]
        if self.closed or not sent:
            return False
        job, context = sent[-1]
        await context.send_input({"change": change})
        if not self.closed and not job.done and job.held_by is None:
            # The agent's code steered it, so a move not made needs no telling.
            await self._take(job.node, "steered", {"steered": change})
        return True

    async def wait_at(self, node: FlowNode, settings: "JobWait.Settings") -> None:
        flow_manager = self._manager()
        if flow_manager is None or self.closed:
            return
        free = [
            job
            for job in self._jobs
            if job.held_by is None and not job.delivered and not job.moving
        ]
        wait = _Wait(
            node,
            first=settings.wait_for == "first",
            cancel_unfinished=settings.cancel_unfinished,
            # A job something is stopping isn't waited for: it won't answer.
            waited=[job for job in free if not job.done and job.stopping is None],
            kept=[job for job in free if job.done],
        )
        if not wait.waited:
            await self._decide(wait, in_time=True)
            return
        for job in wait.waited:
            job.held_by = wait
        self._waits[node] = wait
        # Queued as the node's context was, so the LLM has the node's functions by then.
        prompt = _message(settings.task, run_llm=True)
        await flow_manager.worker.queue_frames([*self._ride(), prompt])
        if not self.closed and not wait.decided:
            wait.task = self._start(self._waiting(wait, settings.timeout_secs), "job_wait", True)

    async def stop_waiting(self, node: FlowNode) -> dict[str, Any] | None:
        """End a wait early by its ``stopped`` exit; what it saves, or None with no wait."""
        wait = self._waits.get(node)
        if wait is None:
            return None
        undelivered = [job for job in [*wait.kept, *wait.waited] if not job.delivered]
        for job in self._release(wait):
            job.delivered = True
        result = self._came(undelivered)
        # Taken while the function's call is in progress, so the move waits for its result.
        await self._take(node, "stopped", result, said=undelivered)
        return result

    def let_go(self, node: FlowNode) -> None:
        """End a wait the call leaves before it decided; what came back rides the next node."""
        wait = self._waits.get(node)
        if wait is None:
            return
        for job in self._release(wait):
            if job.stopping is not None:
                job.delivered = True
            elif job.tell:
                job.delivered = True
                self._riding.append(job)

    def gather(self, node: FlowNode, window: float) -> None:
        if self.closed:
            return
        held = [
            job
            for job in self._running()
            if job.held_by is None and job.tell and job.stopping is None
        ]
        gather = _Gather(window, held)
        for job in held:
            job.held_by = gather

    def _running(self, kind: type["WorkerNode"] | None = None) -> list[_Job]:
        return [
            job
            for job in self._jobs
            if not job.done and (kind is None or issubclass(job.kind, kind))
        ]

    def _start(
        self,
        coroutine: Coroutine[Any, Any, None],
        name: str,
        keep: bool = False,
        context: contextvars.Context | None = None,
    ) -> asyncio.Task | None:
        flow_manager = self._manager()
        if flow_manager is None:
            coroutine.close()
            return None
        # In a fresh context by default: a task started during a node's entry would count
        # as part of it, and an exit it took would be made in place of the entry's own.
        context = context if context is not None else contextvars.Context()
        task = flow_manager.worker.create_task(coroutine, name, context=context)
        if keep:
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
        return task

    def _stop(self, job: _Job, reason: str) -> None:
        job.stopping = reason
        if job.context is not None:
            # In a task of its own, so whoever stops a job never waits on the bus.
            self._start(job.context.cancel(reason), "job_cancel")

    async def _run(self, job: _Job, params: JobParams) -> None:
        flow_manager = self._manager()
        if flow_manager is None:
            return
        # The worker's own CANCELLED, or no answer, ends it cancelled.
        status: _Status = "cancelled"
        response = error = None
        try:
            async with flow_manager.worker.job(job.kind.worker, params=params) as running:
                job.context = running
                if job.stopping is not None:
                    # Stopped before it was sent.
                    await running.cancel(job.stopping)
            if running.status == JobStatus.COMPLETED:
                status, response = "completed", running.response
        except (JobError, JobGroupError) as failure:
            job.stopped = failure.kind == JobErrorKind.STOPPED
            if failure.kind not in (JobErrorKind.CANCELLED, JobErrorKind.STOPPED):
                status, error = "failed", str(failure) or str(failure.kind)
        except asyncio.CancelledError:
            job.status, job.stopped = "cancelled", True
            raise
        except Exception as failure:
            logger.exception(f"Asking worker '{job.kind.worker}' for node '{job.node.name}' failed")
            status, error = "failed", str(failure) or type(failure).__name__
        finally:
            # A job that is over keeps no hold on the worker, and through it the manager.
            job.context = None
        if job.done:
            # The agent's code cancelled it, and it took its route then.
            return
        if job.stopping is not None and status != "completed":
            # Stopped and unanswered, as when its worker never got ready: cancelled.
            status, error = "cancelled", None
        job.status, job.response, job.error = status, response, error
        await self._route(job)

    async def _route(self, job: _Job) -> None:
        """Have what came of a job reach the conversation, once, as it ends."""
        flow_manager = self._manager()
        if flow_manager is None or self.closed or job.stopped or job.delivered:
            return
        if isinstance(job.held_by, _Wait):
            job.held_by.came_back.append(job)
            job.held_by.changed.set()
        elif isinstance(job.held_by, _Gather):
            self._gathered(job.held_by, job)
        else:
            await self._deliver(job.node, _EXITS[job.status], [job], [job])

    def _came(self, jobs: Sequence[_Job]) -> dict[str, Any]:
        return {"jobs": self._saved.jobs, "job_notes": _notes(jobs)}

    async def _deliver(
        self, node: FlowNode, name: str, said: Sequence[_Job], jobs: list[_Job]
    ) -> None:
        """Take ``node``'s exit, saving what came of ``said``, for ``jobs``; if not, tell them."""
        told = [job for job in jobs if job.tell and job.stopping is None]
        for job in jobs:
            job.moving = True
        try:
            notes = _notes(told) if told else None
            taken = await self._take(node, name, self._came(said), notes, said)
        finally:
            for job in jobs:
                job.moving = False
        for job in jobs:
            # One that doesn't tell the bot, untaken, is kept for a wait further on.
            job.delivered = taken or job.tell or job.stopping is not None
        if not taken:
            await self._tell(told)

    async def _take(
        self,
        node: FlowNode,
        name: str,
        result: Any,
        notes: str | None = None,
        said: Sequence[_Job] = (),
    ) -> bool:
        """Take a node's exit; on a drop Flows reports later, tell ``notes``.

        ``said`` are the jobs whose records ``result`` carries in ``jobs``.
        """
        flow_manager = self._manager()
        if flow_manager is None or self.closed:
            return False
        dropping = (name, result, notes or "")
        if notes:
            self._dropping.setdefault(node, []).append(dropping)
        # In before Flows saves the exit, at once or after a node change in progress.
        saving = self._saved.add(said)
        # An error may come after the save, as when the node it leads to fails to enter.
        saved = True
        try:
            taken = saved = await flow_manager.take_exit(name, result, node=node)
        except Exception as error:
            # Its node didn't enter, so the move wasn't made.
            logger.warning(f"Node '{node.name}' couldn't take exit '{name}': {error}")
            taken = False
        finally:
            self._saved.settle(saving, saved)
        if not taken:
            self._forget(node, dropping)
        return taken

    def _forget(self, node: FlowNode, dropping: _Dropping) -> None:
        """Take ``dropping`` out of ``node``'s exits that Flows may drop."""
        kept = [kept for kept in self._dropping.get(node, []) if kept is not dropping]
        if kept:
            self._dropping[node] = kept
        else:
            self._dropping.pop(node, None)

    async def _tell(self, jobs: list[_Job]) -> None:
        for job in jobs:
            job.delivered = True
        flow_manager = self._manager()
        if flow_manager is None or self.closed or not jobs:
            return
        # Upstream from the end, so the assistant aggregator holds it as a function's result.
        frame = _message(_BACK.format(notes=_notes(jobs)), run_llm=not flow_manager.settling)
        await flow_manager.worker.queue_frame(frame, FrameDirection.UPSTREAM)

    async def _waiting(self, wait: _Wait, timeout: float) -> None:
        in_time = True
        try:
            async with asyncio.timeout(timeout):
                while not wait.satisfied:
                    wait.changed.clear()
                    await wait.changed.wait()
        except TimeoutError:
            in_time = False
        if not self.closed and not wait.decided:
            await self._decide(wait, in_time)

    async def _decide(self, wait: _Wait, in_time: bool) -> None:
        """Leave a wait by how what it waited for came back."""
        flow_manager = self._manager()
        if flow_manager is None:
            return
        judged = wait.came_back[:1] if wait.first else wait.waited
        if not in_time:
            how = "timed_out"
        elif all(job.status == "completed" for job in judged):
            how = "complete"
        else:
            how = "failed"
        said = [*wait.kept, *wait.waited]
        # Released before the move, so a job back after it takes its own route.
        await self._deliver(wait.node, how, said, self._release(wait))

    def _release(self, wait: _Wait) -> list[_Job]:
        """End a wait's hold: stop or let go of what isn't back; what is back and undelivered."""
        wait.decided = True
        self._waits.pop(wait.node, None)
        if wait.task is not None and wait.task is not asyncio.current_task():
            wait.task.cancel()
        back = []
        for job in [*wait.kept, *wait.waited]:
            job.held_by = None
            if job.done and not job.delivered:
                back.append(job)
            elif not job.done and wait.cancel_unfinished:
                job.delivered = True
                self._stop(job, "no longer waited for")
        return back

    def _gathered(self, gather: _Gather, job: _Job) -> None:
        if job.stopping is None:
            gather.back.append(job)
        else:
            job.delivered = True
        # However the last one ended, nothing is left to keep the window open for.
        if all(held.done for held in gather.jobs):
            gather.over.set()
        if gather.back and gather.task is None:
            gather.task = self._start(self._window(gather), "job_aggregator", True)

    async def _window(self, gather: _Gather) -> None:
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(gather.window):
                await gather.over.wait()
        gather.task = None
        told, gather.back = gather.back, []
        await self._tell(told)

    def _ride(self) -> list[Frame]:
        """What came back as the call left a wait, to go with the next node's prompt."""
        riding, self._riding = self._riding, []
        if not riding or self.closed:
            return []
        return [_message(_BACK.format(notes=_notes(riding)), run_llm=False)]

    async def _exit_dropped(
        self, flow_manager: Any, node: FlowNode, name: str, result: Any
    ) -> None:
        for dropping in self._dropping.get(node, []):
            # By its result too: a move the application took by the same exit isn't this one.
            if dropping[0] == name and dropping[1] is result:
                self._forget(node, dropping)
                if not self.closed:
                    # The node change that dropped it brings an LLM run for this to ride.
                    frame = _message(_BACK.format(notes=dropping[2]), run_llm=False)
                    await flow_manager.worker.queue_frame(frame, FrameDirection.UPSTREAM)
                return

    async def _node_entered(self, flow_manager: FlowManager, entered: NodeEntered) -> None:
        # After the node's context and before its LLM run, which it rides.
        if riding := self._ride():
            await flow_manager.worker.queue_frames(riding)

    async def _close(self, worker: Any, frame: Frame) -> None:
        self.closed = True
        for task in list(self._tasks):
            task.cancel()
        # It stays, closed, under its manager: what it holds mustn't keep the manager alive.
        self._jobs, self._waits, self._riding = [], {}, []
        self._dropping.clear()


_TRACKERS: "weakref.WeakKeyDictionary[FlowManager, _Jobs]" = weakref.WeakKeyDictionary()


def _tracker(flow_manager: FlowManager) -> _Jobs:
    """The manager's tracker, started if it has none, so every exit for jobs shares its ``jobs``."""
    jobs = _TRACKERS.get(flow_manager)
    if jobs is None:
        jobs = _TRACKERS[flow_manager] = _Jobs(flow_manager)
    return jobs


class JobAggregator(Node):
    """Tells the LLM what comes back of several jobs together.

    As the call arrives it holds every running job that tells the bot, that no
    other node holds and that nothing is stopping, and leaves by ``collected``.
    The first answer opens a window; when it closes, after ``window_secs`` or
    once nothing it holds is still running, the LLM is told of everything back
    by then in one message, and takes one turn. An answer after that opens
    another. A job the agent's own code stopped isn't told. A job it holds
    takes none of its worker node's exits.
    """

    type = "job_aggregator"
    display = NodeDisplay(title="Gather the answers", category="Workers")
    respond_immediately = False
    collected = outcome("collected")

    class Settings(NodeSettings):
        """How long answers are gathered before the LLM is told."""

        window_secs: float = setting(
            1.0,
            title="Gather for (seconds)",
            description="What comes back this long after the first answer is told with it.",
            min=0.1,
            max=10,
        )

    @on_enter
    @classmethod
    async def gather(cls, flow_manager: FlowManager, node: FlowNode) -> None:
        """Hold the jobs still running, and move on by ``collected``."""
        jobs = _TRACKERS.get(flow_manager)
        if jobs is not None:
            jobs.gather(node, cls.Settings.from_node(node).window_secs)
        await flow_manager.take_exit("collected", node=node)


class JobWait(Node):
    """Waits with the caller for the jobs still running, up to a time limit.

    As the call arrives it holds every running job that no other node holds
    and nothing is stopping, and gives the LLM ``task`` to keep the caller
    company. It leaves by ``complete`` when they are back (or the first is, if
    ``wait_for`` is ``"first"``), or ``failed`` if what it waited for failed
    or was stopped; by ``timed_out`` when the time is up first; and by
    ``stopped`` when the LLM calls ``stop_waiting``, whose result says what
    came back. With nothing running it leaves by ``complete`` at once, and the
    LLM hears nothing of waiting. Each exit saves ``job_notes``, a line for
    each job it held, back or not, and for each job over before the call
    arrived that nothing delivered; and ``jobs`` (see
    :mod:`~pipecat.flows.graph.workers`).

    What isn't back when it decides, or when the call leaves first, is stopped
    and never told; with ``cancel_unfinished`` off it is let go of instead, and
    ends as if no wait had held it. When the call leaves before the wait
    decided, what came back is told with the next node's prompt, unless its
    worker node doesn't tell the bot; a node after it that resets the context
    before the LLM runs drops it. If the exit it decides on isn't taken, the
    LLM is told what came back, as for a worker node.
    """

    type = "job_wait"
    display = NodeDisplay(title="Wait for the workers", category="Workers")
    respond_immediately = False
    complete = outcome("complete", save=_CAME)
    timed_out = outcome("timed_out", label="timed out", save=_CAME)
    failed = outcome("failed", save=_CAME)
    stopped = outcome("stopped", label="stopped waiting", save=_CAME)

    class Settings(NodeSettings):
        """How long to wait, for what, and what the LLM does meanwhile."""

        task: Annotated[str, Field(pattern=_AS_WRITTEN)] = setting(
            _WAITING,
            title="While waiting",
            description=(
                "What the LLM does while the caller waits, given only when they do. It is sent "
                "as written, so it can't name state with {{ }}."
            ),
        )
        timeout_secs: float = setting(20, title="Wait at most (seconds)", min=1)
        wait_for: Literal["all", "first"] = setting(
            "all",
            title="Carry on when",
            choices={"all": "Everything is back", "first": "The first answer is back"},
        )
        cancel_unfinished: bool = setting(
            True,
            title="Stop what isn't back",
            description=(
                "Off, what isn't back when the call moves on ends as if no wait had held it: "
                "by its worker node's exit, or told."
            ),
        )

    @function
    @staticmethod
    async def stop_waiting(flow_manager: FlowManager, node: FlowNode) -> dict[str, Any]:
        """Stop waiting, when the caller would rather not wait."""
        jobs = _TRACKERS.get(flow_manager)
        saved = await jobs.stop_waiting(node) if jobs else None
        if saved is None:
            # The wait has decided, and the call is on its way out.
            return {"waiting": False}
        # A copy: the function's result holds ``jobs`` as it is now.
        return {**saved, "jobs": dict(saved["jobs"])}

    @on_enter
    @classmethod
    async def collect(cls, flow_manager: FlowManager, node: FlowNode) -> None:
        """Hold the jobs still running, and wait for them."""
        await _tracker(flow_manager).wait_at(node, cls.Settings.from_node(node))

    @on_leave
    @staticmethod
    async def let_go(flow_manager: FlowManager, node: FlowNode) -> None:
        """Stop waiting, without waiting on any worker."""
        jobs = _TRACKERS.get(flow_manager)
        if jobs is not None:
            jobs.let_go(node)


class WorkerNode(Node):
    """Base of a node type that hands a job to one of the agent's workers and moves on.

    Subclass it for each worker, naming it in ``worker``. As the call arrives
    the node sends the worker a job, whose payload is :meth:`payload`, and
    leaves by ``started``. Registering a subclass brings :class:`JobAggregator`
    and :class:`JobWait` too, unless subclasses of them are registered.

    Its other exits are ``later``, taken from wherever the call is by then as
    :meth:`~pipecat.flows.FlowManager.take_exit` allows, and needn't be wired:

    - ``complete`` when the worker answers;
    - ``failed`` when it fails, times out or isn't ready in time;
    - ``cancelled`` when the job is stopped, by the agent's code, from outside
      it, or by the worker;
    - ``steered`` when :meth:`steer` sends a change, saved as ``steered``.

    The first three save ``job_notes`` and ``jobs`` (see
    :mod:`~pipecat.flows.graph.workers`). When a job ends and its exit isn't
    taken, the LLM is told of it instead, unless the agent's own code stopped
    it or ``tell_bot`` is off. A job held by a wait or an aggregator takes
    none of these exits: that node says what came of it.

    Attributes:
        worker: The name of the worker, as it is registered on the bus.
        job: The name of the worker's ``@job`` handler, or None for its
            ``on_job_request``.
        steerable: Whether the worker takes a change to a job it is doing,
            sent as ``{"change": <words>}`` to its ``on_job_input``.
        reads: Optional literal state keys. A missing key is sent as None.
        read_paths: Required state paths. The default payload follows each
            path through mappings and sends the value under its full name.
    """

    worker: ClassVar[str]
    job: ClassVar[str | None] = None
    steerable: ClassVar[bool] = False
    reads: ClassVar[Sequence[str]] = ()
    read_paths: ClassVar[Sequence[str]] = ()

    display = NodeDisplay(category="Workers")
    respond_immediately = False
    _companions = (JobAggregator, JobWait)

    started = outcome("started")
    complete = outcome("complete", label="answered", later=True, save=_CAME)
    failed = outcome("failed", later=True, save=_CAME)
    cancelled = outcome("cancelled", label="stopped", later=True, save=_CAME)
    steered = outcome("steered", later=True, save={"steered": "The change sent to the worker."})

    class Settings(NodeSettings):
        """How long the worker has, and whether the LLM hears of what comes back by itself."""

        timeout_secs: float = setting(
            60,
            title="Time the worker has (seconds)",
            description="Covers both the wait for the worker to be ready and the job itself.",
            min=1,
        )
        tell_bot: bool = setting(
            True,
            title="Tell the bot when it's back",
            description=(
                "Off, only an exit or a wait says what came back. On, the LLM is told the "
                "rest as it comes back, and replies."
            ),
        )

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Check that a worker node type names its worker."""
        super().__init_subclass__(**kwargs)
        named = getattr(cls, "worker", None)
        if hasattr(cls, "type") and not (isinstance(named, str) and named):
            raise NodeDeclarationError(
                f"{cls.__module__}.{cls.__qualname__}: a worker node type names its worker in "
                "`worker`"
            )
        if isinstance(cls.reads, str):
            raise NodeDeclarationError(
                f"{cls.__module__}.{cls.__qualname__}: `reads` lists state keys, not one string"
            )

        if isinstance(cls.read_paths, str):
            raise NodeDeclarationError("`read_paths` lists state paths, not one string")
        for path in cls.read_paths:
            _path(path, "worker read")
            if path in cls.reads:
                raise NodeDeclarationError(f"{path!r} is in both reads and read_paths")

    @classmethod
    def _state_access(cls) -> _Access:
        if cls.payload.__func__ is not WorkerNode.payload.__func__:
            return _access(cls.payload)
        return _Access(reads=tuple(cls.read_paths), keys=tuple(cls.reads))

    @classmethod
    def payload(cls, flow_manager: FlowManager, settings: NodeSettings) -> dict[str, Any]:
        """Say what the worker is sent. Override it to send something else.

        It runs inside the node's entry, so it must be quick. If it raises,
        the error is logged, nothing is handed out, and the call stays at the
        node.

        Args:
            flow_manager: The call's flow manager.
            settings: The node's settings.

        Returns:
            Literal keys and resolved paths under ``state``, plus the node's
            settings under ``settings`` except its prompts.

        Raises:
            KeyError: A required path is missing from the call's state.
        """
        values = {key: flow_manager.state.get(key) for key in cls.reads}
        for path in cls.read_paths:
            current: Any = flow_manager.state
            for part in path.split("."):
                if not isinstance(current, Mapping) or part not in current:
                    raise KeyError(f"worker {cls.type!r} needs state path {path!r}")
                current = current[part]
            values[path] = current
        return {
            "state": values,
            "settings": settings.model_dump(mode="json", exclude=set(_PROMPTS)),
        }

    @classmethod
    async def steer(cls, flow_manager: FlowManager, change: str) -> bool:
        """Send a change to the newest running job of this node type, from the agent's code.

        The worker gets ``{"change": change}`` in its ``on_job_input``. Unless
        a wait or an aggregator holds the job, its node then takes its
        ``steered`` exit; if that isn't taken, the LLM is told nothing.

        Args:
            flow_manager: The call's flow manager.
            change: What is to change, in words.

        Returns:
            Whether a change was sent: False if no job of the type is running
            and sent, its worker takes no change, or the call is over.
        """
        jobs = _TRACKERS.get(flow_manager)
        return jobs is not None and await jobs.steer(cls, change)

    @classmethod
    async def cancel(cls, flow_manager: FlowManager, reason: str | None = None) -> bool:
        """Stop every running job of this node type, from the agent's code.

        Each job ends cancelled at once, whatever its worker answers after,
        and the worker is told in the background, so this never waits on a
        worker. Before this returns, each job takes its ``cancelled`` exit, or
        the node holding it hears it ended, and a wait that then has what it
        waited for takes its exit; cancelling the call doesn't stop that. The
        LLM is never told of these jobs. From an LLM function, the moves wait
        for the function's result, and the LLM runs once, at the node they
        lead to.

        Args:
            flow_manager: The call's flow manager.
            reason: Why, for the worker. Defaults to ``"cancelled"``.

        Returns:
            Whether it stopped any job: False if none was running that
            wasn't being stopped already, or the call is over.
        """
        jobs = _TRACKERS.get(flow_manager)
        return jobs is not None and await jobs.cancel(cls, reason)

    @on_enter
    @classmethod
    async def hand_out(cls, flow_manager: FlowManager, node: FlowNode) -> None:
        """Hand the job to the worker, and move on by ``started``."""
        _tracker(flow_manager).dispatch(cls, node, cls.Settings.from_node(node))
        await flow_manager.take_exit("started", node=node)
