#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Worker runner for managing worker execution and orchestration.

This module provides the :class:`WorkerRunner` class. It runs
:class:`~pipecat.workers.base_worker.BaseWorker` instances (including
:class:`~pipecat.pipeline.worker.PipelineWorker`) to completion, owning the
shared :class:`~pipecat.bus.WorkerBus`, the worker registry, and the worker
manager that backs the entire session.

For a typical single-pipeline bot, register the worker with
:meth:`WorkerRunner.add_workers` and then call :meth:`WorkerRunner.run`:

.. code-block:: python

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await runner.run()

For multi-worker setups, register every worker the same way:

.. code-block:: python

    runner = WorkerRunner()
    await runner.add_workers(CodeWorker("code-worker", ...), worker)
    await runner.run()

By default, ``run()`` ends once every root worker has finished — so a
single-pipeline bot naturally ends when its pipeline does. Multi-worker
bots whose helpers run forever (e.g. waiting for bus messages) end by
calling :meth:`WorkerRunner.end` / :meth:`WorkerRunner.cancel` from
an event handler (typically on transport disconnect). For long-lived
hosts that add and remove workers over many sessions (e.g. a FastAPI
server), pass ``auto_end=False`` to ``run()`` so the runner does not
exit when no workers are left.
"""

import asyncio
import gc
import signal
import uuid
from dataclasses import dataclass, field

from loguru import logger

from pipecat.bus import (
    AsyncQueueBus,
    BusAddWorkerMessage,
    BusCancelMessage,
    BusCancelWorkerMessage,
    BusEndMessage,
    BusEndWorkerMessage,
    BusMessage,
    BusWorkerFinishedMessage,
    BusWorkerRegistryMessage,
    WorkerBus,
)
from pipecat.bus.subscriber import BusSubscriber
from pipecat.pipeline.worker import PipelineWorker
from pipecat.registry import WorkerRegistry
from pipecat.registry.types import WorkerReadyData, WorkerRegistryEntry
from pipecat.utils.asyncio.task_manager import (
    BaseTaskManager,
    TaskManager,
)
from pipecat.utils.base_object import BaseObject
from pipecat.utils.deprecation import warn_deprecated
from pipecat.utils.startup import run_setup_hook
from pipecat.workers.base_worker import BaseWorker, WorkerParams


@dataclass
class _WorkerEntry:
    """A worker registered on the runner and its background asyncio worker."""

    worker: BaseWorker
    runner_task: asyncio.Task | None = field(default=None, repr=False)


class WorkerRunner(BaseObject, BusSubscriber):
    """Manages worker execution.

    Provides a high-level interface for running workers with
    automatic signal handling (SIGINT/SIGTERM), optional garbage
    collection, proper cleanup of resources, and a worker bus + registry
    for multi-worker orchestration.

    Two entry points:

    - :meth:`add_workers(*workers)` — register one or more workers on the
      runner's bus and start them in the background. Workers run
      concurrently and remaining workers are cancelled when the runner
      ends.
    - :meth:`run` — block until the runner ends. By default
      (``auto_end=True``) the runner ends once every root worker has
      finished; pass ``auto_end=False`` to keep the runner up until
      :meth:`end` / :meth:`cancel` is called.

    Event handlers available:

    - ``on_ready`` — fired after the runner has finished its
      initialization and any added workers have been started.
    - ``on_error`` — fired when starting an added worker fails.
    """

    def __init__(
        self,
        *,
        name: str | None = None,
        bus: WorkerBus | None = None,
        handle_sigint: bool = True,
        handle_sigterm: bool = False,
        force_gc: bool = False,
        check_dangling_tasks: bool = True,
        loop: asyncio.AbstractEventLoop | None = None,
        task_manager: BaseTaskManager | None = None,
    ):
        """Initialize the worker runner.

        Args:
            name: Optional name for the runner instance. Defaults to a
                UUID-based name. Must be unique across runners in a
                distributed setup.
            bus: Optional :class:`WorkerBus`. Defaults to a new
                in-process :class:`AsyncQueueBus`.
            handle_sigint: Whether to automatically handle SIGINT signals.
            handle_sigterm: Whether to automatically handle SIGTERM signals.
            force_gc: Whether to force garbage collection once every worker
                has been torn down.
            check_dangling_tasks: Whether to warn about tasks left running on
                the shared task manager once every worker has finished.
            task_manager: Optional task manager for handling asyncio tasks.
            loop: Event loop to use. If None, uses the current running loop.

                .. deprecated:: 1.5.0
                    Use ``task_manager`` (which owns its own loop) instead.
                    ``loop`` will be removed in 2.0.0.
        """
        task_manager = task_manager or TaskManager(loop=loop or asyncio.get_running_loop())
        super().__init__(name=name or f"runner-{uuid.uuid4().hex[:8]}", task_manager=task_manager)

        self._bus: WorkerBus = bus or AsyncQueueBus()
        self._registry = WorkerRegistry(runner_name=self.name)
        self._check_dangling_tasks = check_dangling_tasks

        if loop is not None:
            warn_deprecated(
                "`loop` is deprecated since 1.5.0 and will be removed in 2.0.0. "
                "Use `task_manager` instead.",
                stacklevel=2,
            )

        self._entries: dict[str, _WorkerEntry] = {}
        self._known_runners: set[str] = set()
        self._running: bool = False
        self._auto_end: bool = True
        self._cancel_reason: str | None = None
        self._shutdown_event = asyncio.Event()
        self._sig_task: asyncio.Task | None = None

        self._handle_sigint = handle_sigint
        self._handle_sigterm = handle_sigterm
        self._force_gc = force_gc

        self._register_event_handler("on_ready")
        self._register_event_handler("on_error")

    @property
    def bus(self) -> WorkerBus:
        """The bus this runner hosts; shared across launched workers."""
        return self._bus

    @property
    def registry(self) -> WorkerRegistry:
        """The worker registry this runner owns."""
        return self._registry

    def get_worker(self, name: str) -> BaseWorker | None:
        """Look up a worker running on this runner by name.

        Only workers added to this runner have a local instance to return.
        A worker on another runner is addressable over the bus by name but
        has no object here, so it looks the same as an unknown name.

        Args:
            name: The name the worker was created with.

        Returns:
            The worker, or None if this runner has no worker by that name.
            A worker that has finished is no longer on the runner.
        """
        entry = self._entries.get(name)
        if entry is None or entry.worker.has_finished():
            return None
        return entry.worker

    async def add_workers(self, *workers: BaseWorker) -> None:
        """Add one or more workers to the runner.

        Adding a worker attaches it to the runner's bus and registry, and
        starts it in the background. If the runner is not yet running
        (``add_workers`` was called before :meth:`run`), workers are
        queued and started during run setup; if the runner is already
        running, each worker starts immediately.

        Every added worker is a peer: the runner privileges none of them.
        They run concurrently, and whichever are still running when the
        runner ends are cancelled. A worker's name is taken while it runs:
        adding another worker with the same name is skipped. Once a worker
        has finished (its :meth:`~BaseWorker.wait` has returned), the runner
        and its registry forget it, so a new worker can use that name. With
        ``auto_end=True`` the runner ends once every root worker has
        finished, so a worker that never finishes on its own, such as a
        bus-only one waiting for messages, keeps it up until :meth:`end` or
        :meth:`cancel` is called.

        Args:
            *workers: One or more workers to add.
        """
        for worker in workers:
            # A finished worker may still be cleaning up; it gives up its name
            # now rather than when its task returns.
            existing = self._entries.get(worker.name)
            if existing and existing.worker.has_finished():
                await self._forget_worker(existing.worker)
            if worker.name in self._entries:
                logger.error(
                    f"WorkerRunner '{self}': worker '{worker.name}' already exists, skipping"
                )
                continue
            # ``attach`` is async because it also subscribes the worker
            # to the bus — eager subscription is required so workers
            # added later are listening before earlier workers emit
            # their first messages.
            await worker.attach(registry=self._registry, bus=self._bus, worker_runner=self)
            await self._registry.watch(worker.name, self._on_local_worker_ready)
            entry = _WorkerEntry(worker=worker)
            self._entries[worker.name] = entry
            logger.debug(f"WorkerRunner '{self}': added worker '{worker.name}'")

            if self._running:
                await self._start_worker(entry)

    async def run(
        self,
        worker: BaseWorker | None = None,
        *,
        auto_end: bool = True,
    ) -> None:
        """Run all added workers until the runner is stopped.

        By default (``auto_end=True``), the runner ends once every root
        worker has finished — so a single-pipeline bot naturally ends
        when its pipeline does. Multi-worker bots whose helpers run
        forever (e.g. waiting for bus messages) end by calling
        :meth:`end` / :meth:`cancel` from an event handler (typically on
        transport disconnect). For long-lived hosts that add and remove
        workers over many sessions (e.g. a FastAPI server), pass
        ``auto_end=False`` so the runner does not exit when no workers
        are left.

        Args:
            worker: Optional worker to run.

                .. deprecated:: 1.3.0
                    Register the worker with :meth:`add_workers` before
                    calling ``run()`` instead.
                    Will be removed in 2.0.0.

            auto_end: When ``True`` (the default), the runner ends once
                every root worker has finished. When ``False``, the
                runner blocks until :meth:`end` or :meth:`cancel` is
                called.
        """
        if worker is not None:
            warn_deprecated(
                "`WorkerRunner.run(worker)` is deprecated since 1.3.0 and will be removed in "
                "2.0.0. Use `WorkerRunner.add_workers()` before `run()` instead.",
                stacklevel=2,
            )

        logger.debug(f"WorkerRunner '{self}': started running")
        self._auto_end = auto_end
        self._shutdown_event.clear()

        # A worker passed here is added like any other: ``add_workers``
        # attaches it to the bus and registry, and ``_setup_session`` then
        # starts every entry through the same code path.
        if worker is not None:
            await self.add_workers(worker)

        await self._setup_session()
        await self._call_event_handler("on_ready")

        # Wait for shutdown. With ``auto_end=True``, ``_run_worker`` sets
        # ``_shutdown_event`` once the last root worker finishes.
        try:
            await self._shutdown_event.wait()
        except asyncio.CancelledError:
            pass

        try:
            # Cancel any worker still going and wait for it to finish.
            await self._cancel_spawned_workers()

            # Cleanup base object.
            await self.cleanup()

            # If we are cancelling through a signal, make sure we wait for it so
            # everything gets cleaned up nicely.
            if self._sig_task:
                await self._sig_task
        finally:
            await self._bus.stop()
            self._running = False

        if self._force_gc:
            await self._gc_collect()

        # Report dangling tasks on the shared task manager after everything has
        # been torn down. Workers sharing this task manager leave the report to
        # us; only workers with their own task manager report themselves.
        self._print_dangling_tasks()

        logger.debug(f"WorkerRunner '{self}': finished running")

    async def stop_when_done(self) -> None:
        """Schedule all root pipeline workers to stop when their current processing is complete."""
        logger.debug(f"WorkerRunner '{self}': scheduled to stop when all workers are done")
        await asyncio.gather(
            *[
                entry.worker.stop_when_done()
                for entry in self._entries.values()
                if isinstance(entry.worker, PipelineWorker) and entry.worker.parent is None
            ]
        )

    async def end(self, reason: str | None = None) -> None:
        """Gracefully end all running workers.

        Idempotent; subsequent calls are ignored.

        Args:
            reason: Optional human-readable reason for ending.
        """
        if self._shutdown_event.is_set():
            return
        logger.debug(f"WorkerRunner '{self}': ending gracefully (reason={reason})")
        self._shutdown_event.set()
        await self._finish_running_workers(BusEndWorkerMessage, reason)

    async def cancel(self, reason: str | None = None) -> None:
        """Immediately cancel all running workers.

        Signals shutdown, which :meth:`run` answers by cancelling every
        worker still going and waiting for it. Idempotent; subsequent
        calls are ignored.

        Args:
            reason: Optional human-readable reason for cancelling. Reaches
                each worker on the cancel message sent as the runner exits.
        """
        if self._shutdown_event.is_set():
            return
        logger.debug(f"WorkerRunner '{self}': cancelling (reason={reason})")
        self._cancel_reason = reason
        self._shutdown_event.set()

    async def on_bus_message(self, message: BusMessage) -> None:
        """Process incoming bus messages for runner-level concerns."""
        if message.source == self.name:
            return
        if isinstance(message, BusEndMessage):
            self.create_task(self.end(message.reason), "end")
        elif isinstance(message, BusCancelMessage):
            self.create_task(self.cancel(message.reason), "cancel")
        elif isinstance(message, BusAddWorkerMessage) and message.worker:
            await self.add_workers(message.worker)
        elif isinstance(message, BusWorkerRegistryMessage):
            await self._handle_worker_registry(message)

    async def _setup_session(self) -> None:
        """One-time per-run setup: worker manager, bus, signal handlers, launched workers."""
        if self._running:
            return
        await self._bus.setup(self.task_manager)

        if self._handle_sigint:
            self._setup_sigint()
        if self._handle_sigterm:
            self._setup_sigterm()

        await self._bus.subscribe(self)
        await self._bus.start()

        await self._load_setup_files()

        # Running from here on, so a worker that adds another one while it
        # starts gets it started right away through add_workers().
        self._running = True

        for entry in list(self._entries.values()):
            await self._start_worker(entry)

    async def _cancel_spawned_workers(self) -> None:
        """Cancel every worker still going and wait for it to finish.

        The one place the runner cancels its workers, reached on every
        way out: an ended session, a cancelled one, or the last root
        worker finishing. A worker whose task has already finished is
        left alone.
        """
        running = await self._finish_running_workers(
            BusCancelWorkerMessage, self._cancel_reason or "runner exiting"
        )
        await asyncio.gather(
            *(entry.runner_task for entry in running if entry.runner_task),
            return_exceptions=True,
        )

    async def _finish_running_workers(
        self,
        message_class: type[BusEndWorkerMessage] | type[BusCancelWorkerMessage],
        reason: str | None,
    ) -> list[_WorkerEntry]:
        """Ask each root worker that has not finished to wind down.

        Both messages this takes end a worker, gracefully or not. A worker
        whose task has already finished is skipped; one that has not
        started yet has not finished either, so it is still told.

        Sending is all this does. The worker finishes in its own time, which
        is what the returned entries are for.

        Args:
            message_class: The per-worker message to send.
            reason: Optional human-readable reason, carried on each message.

        Returns:
            The entries that were messaged, root or otherwise.
        """
        # A worker with no task has not started rather than finished, so it
        # is still owed the message.
        running = [
            entry
            for entry in self._entries.values()
            if not (entry.runner_task and entry.runner_task.done())
        ]
        for entry in running:
            if entry.worker.parent is None:
                await self._bus.send(
                    message_class(source=self.name, target=entry.worker.name, reason=reason)
                )
        return running

    async def _load_setup_files(self) -> None:
        """Run ``setup_worker_runner`` from each file in ``PIPECAT_SETUP_FILES``.

        A setup file may define ``setup_worker_runner(runner)`` to add
        workers, attach event handlers, or wire other runner-level
        configuration.
        """
        await run_setup_hook(target=self, function_name="setup_worker_runner")

    async def _start_worker(self, entry: _WorkerEntry) -> None:
        """Run a registered worker as a background asyncio worker."""
        worker = entry.worker
        logger.debug(f"WorkerRunner '{self}': starting worker '{worker.name}'")

        entry.runner_task = self.create_task(
            self._run_worker(worker),
            f"task_{worker.name}",
        )
        # Add the worker to event loop right away without needing to `await`.
        await asyncio.sleep(0)

    async def _run_worker(self, worker: BaseWorker) -> None:
        """Drive a registered worker to completion."""
        try:
            params = WorkerParams(task_manager=self.task_manager)
            await worker.run(params)
        except asyncio.CancelledError:
            pass
        finally:
            await self._forget_worker(worker)
            # End the runner once every root worker has finished. The
            # current worker's task is still "running" (we're inside its
            # body), so exclude it from the check.
            if self._auto_end and worker.parent is None:
                others_running = any(
                    e.runner_task is not None and not e.runner_task.done()
                    for e in self._entries.values()
                    if e.worker.parent is None and e.worker is not worker
                )
                if not others_running:
                    self._shutdown_event.set()

    async def _forget_worker(self, worker: BaseWorker) -> None:
        """Drop a finished worker from the runner, the registry, the bus and its parent.

        Frees its name, so a new worker can be added under it. The bus keeps
        one subscription per name, so the finished worker is unsubscribed too;
        otherwise it would keep receiving the new worker's messages. Only this
        runner's registry forgets it: other runners that learned about it
        through a registry message still list it. A child's parent hears about
        it over the bus, after any error the child reported.
        """
        entry = self._entries.get(worker.name)
        if entry is None or entry.worker is not worker:
            return
        # Free the name in the registry before the first await, so a worker
        # added under it meanwhile isn't refused by the registry.
        del self._entries[worker.name]
        self._registry.unregister(
            WorkerReadyData(worker_name=worker.name, runner=self._registry.runner_name)
        )
        await self._bus.unsubscribe(worker)
        if worker.parent:
            await self._bus.send(
                BusWorkerFinishedMessage(
                    source=self.name, target=worker.parent, worker_name=worker.name
                )
            )
        logger.debug(f"WorkerRunner '{self}': removed finished worker '{worker.name}'")

    async def _on_local_worker_ready(self, data: WorkerReadyData) -> None:
        """Called when a local added worker registers as ready."""
        if data.runner != self.name:
            return
        entry = self._entries.get(data.worker_name)
        if not entry or entry.worker.parent is not None:
            return
        await self._send_registry()

    async def _send_registry(self) -> None:
        """Broadcast this runner's workers to the bus."""
        workers = [
            WorkerRegistryEntry(
                name=entry.worker.name,
                parent=entry.worker.parent,
                active=entry.worker.active,
                bridged=entry.worker.bridged,
                started_at=entry.worker.started_at,
            )
            for entry in self._entries.values()
        ]
        if workers:
            names = [w.name for w in workers]
            logger.debug(f"WorkerRunner '{self}': broadcasting registry: {names}")
            await self._bus.send(
                BusWorkerRegistryMessage(
                    source=self.name,
                    runner=self.name,
                    workers=workers,
                )
            )

    async def _handle_worker_registry(self, message: BusWorkerRegistryMessage) -> None:
        """Handle a registry message from a remote runner."""
        worker_names = [w.name for w in message.workers]
        logger.debug(
            f"WorkerRunner '{self}': received registry from '{message.runner}' "
            f"with workers: {worker_names}"
        )
        for entry in message.workers:
            await self._registry.register(
                WorkerReadyData(worker_name=entry.name, runner=message.runner)
            )
        if message.runner not in self._known_runners:
            self._known_runners.add(message.runner)
            logger.debug(
                f"WorkerRunner '{self}': new runner '{message.runner}', sending our registry back"
            )
            await self._send_registry()

    def _setup_sigint(self) -> None:
        """Set up SIGINT handler for graceful shutdown."""
        try:
            loop = asyncio.get_running_loop()
            loop.add_signal_handler(signal.SIGINT, lambda *args: self._sig_handler())
        except NotImplementedError:
            # Windows fallback
            signal.signal(signal.SIGINT, lambda s, f: self._sig_handler())

    def _setup_sigterm(self) -> None:
        """Set up SIGTERM handler for graceful shutdown."""
        try:
            loop = asyncio.get_running_loop()
            loop.add_signal_handler(signal.SIGTERM, lambda *args: self._sig_handler())
        except NotImplementedError:
            # Windows fallback
            signal.signal(signal.SIGTERM, lambda s, f: self._sig_handler())

    def _sig_handler(self) -> None:
        """Handle interrupt signals by cancelling the runner."""
        if not self._sig_task:
            self._sig_task = asyncio.create_task(self._sig_cancel())

    async def _sig_cancel(self) -> None:
        """Cancel the runner due to signal interruption."""
        logger.warning(f"WorkerRunner '{self}': interruption detected, cancelling.")
        await self.cancel(reason="interrupt signal")

    async def _gc_collect(self) -> None:
        """Force garbage collection and log results."""
        collected = await asyncio.to_thread(gc.collect)
        logger.debug(f"Garbage collector: collected {collected} objects.")
        logger.debug(f"Garbage collector: uncollectable objects {gc.garbage}")

    def _print_dangling_tasks(self) -> None:
        """Warn about tasks left running on the task manager this runner owns."""
        if self._check_dangling_tasks:
            tasks = [t.get_name() for t in self.task_manager.current_tasks()]
            if tasks:
                logger.warning(f"{self} dangling tasks detected: {tasks}")
