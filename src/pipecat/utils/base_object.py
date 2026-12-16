#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Base object class providing event handling and lifecycle management.

This module provides the foundational BaseObject class that offers common
functionality including unique identification, naming, event handling,
and async cleanup for all Pipecat components.
"""

import asyncio
import inspect
import traceback
from abc import ABC
from collections.abc import Coroutine
from contextvars import Context
from dataclasses import dataclass
from typing import Any

from loguru import logger

from pipecat.utils.asyncio.task_manager import BaseTaskManager
from pipecat.utils.utils import obj_count, obj_id


@dataclass
class EventHandler:
    """Data class to store event handlers information.

    This data class stores the event name, a list of handlers to run for this
    event, and whether these handlers will be executed in a task.

    Parameters:
        name (str): The name of the event handler.
        handlers (List[Any]): A list of functions to be called when this event is triggered.
        is_sync (bool): Indicates whether the functions are executed in a task.
        skip_if_running (bool): Whether a call of the event is skipped while a
            handler task from an earlier call is still running.

    """

    name: str
    handlers: list[Any]
    is_sync: bool
    skip_if_running: bool = False


class BaseObject(ABC):
    """Abstract base class providing common functionality for Pipecat objects.

    Provides unique identification, naming, event handling capabilities,
    and async lifecycle management for all Pipecat components. All major
    classes in the framework should inherit from this base class.
    """

    def __init__(
        self,
        *,
        name: str | None = None,
        task_manager: BaseTaskManager | None = None,
        **kwargs,
    ):
        """Initialize the base object.

        Args:
            name: Optional custom name for the object. If not provided,
                generates a name using the class name and instance count.
            task_manager: Optional task manager for handling asyncio tasks.
            **kwargs: Additional arguments passed to parent class.
        """
        self._id: int = obj_id()
        self._name = name or f"{self.__class__.__name__}#{obj_count(self)}"
        self._task_manager = task_manager

        # Registered event handlers.
        self._event_handlers: dict[str, EventHandler] = {}

        # Set of tasks being executed. When a task finishes running it gets
        # automatically removed from the set. When we cleanup we wait for all
        # event tasks still being executed.
        self._event_tasks = set()

    @property
    def id(self) -> int:
        """Get the unique identifier for this object.

        Returns:
            The unique integer ID assigned to this object instance.
        """
        return self._id

    @property
    def name(self) -> str:
        """Get the name of this object.

        Returns:
            The object's name, either custom-provided or auto-generated.
        """
        return self._name

    @property
    def task_manager(self) -> BaseTaskManager:
        """Get the task manager for this object.

        Returns:
            The task manager instance.

        Raises:
            Exception: If the task manager is not initialized.
        """
        if not self._task_manager:
            raise Exception(f"{self}: TaskManager is not initialized.")
        return self._task_manager

    async def setup(self, task_manager: BaseTaskManager):
        """Wire the object up with a task manager.

        Owners of a :class:`BaseObject` should call this on their child objects
        to propagate the task manager down. Subclasses that own other
        :class:`BaseObject` instances should override and forward::

            async def setup(self, task_manager):
                await super().setup(task_manager)
                await self._child.setup(task_manager)

        Args:
            task_manager: The task manager to associate with this instance.
        """
        self._task_manager = task_manager

    def create_task(
        self,
        coroutine: Coroutine,
        name: str | None = None,
        context: Context | None = None,
    ) -> asyncio.Task:
        """Create a new task managed by this object's task manager.

        Args:
            coroutine: The coroutine to run in the task.
            name: Optional name for the task.
            context: Optional context manager to use when creating the task.

        Returns:
            The created asyncio task.
        """
        if not name:
            # Native coroutines expose ``cr_code``; fall back to a generic
            # name for any other awaitable subtype.
            cr_code = getattr(coroutine, "cr_code", None)
            name = getattr(cr_code, "co_name", "task")
        return self.task_manager.create_task(coroutine, f"{self}::{name}", context)

    async def cancel_task(self, task: asyncio.Task, timeout: float | None = 1.0):
        """Cancel a task managed by this object's task manager.

        A default timeout of 1 second is used in order to avoid potential
        freezes caused by certain libraries that swallow
        :class:`asyncio.CancelledError`.

        Args:
            task: The task to cancel.
            timeout: Optional timeout for task cancellation.
        """
        await self.task_manager.cancel_task(task, timeout)

    async def cleanup(self):
        """Clean up resources and wait for running event handlers to complete.

        This method should be called when the object is no longer needed.
        It waits for all currently executing event handler tasks to finish
        before returning, except the one it is called from, since a task
        can't wait for itself.
        """
        current = asyncio.current_task()
        event_tasks = [(name, task) for name, task in self._event_tasks if task is not current]
        if event_tasks:
            event_names, tasks = zip(*event_tasks)
            logger.debug(f"{self}: waiting on event handlers to finish {list(event_names)}...")
            await asyncio.wait(tasks)

    def _clear_event_handlers(self):
        """Drop every registered handler, keeping the events registered.

        For objects that are used once, after their last event: handlers are
        usually closures over the objects around them, which would otherwise
        keep this object and its owner alive in a reference cycle.
        """
        for event_handler in self._event_handlers.values():
            event_handler.handlers.clear()

    def event_handler(self, event_name: str):
        """Decorator for registering event handlers.

        Args:
            event_name: The name of the event to handle.

        Returns:
            The decorator function that registers the handler.
        """

        def decorator(handler):
            self.add_event_handler(event_name, handler)
            return handler

        return decorator

    def add_event_handler(self, event_name: str, handler):
        """Add an event handler for the specified event.

        Args:
            event_name: The name of the event to handle.
            handler: The function to call when the event occurs.
                Can be sync or async.
        """
        if event_name in self._event_handlers:
            self._event_handlers[event_name].handlers.append(handler)
        else:
            logger.warning(f"{self}: event handler {event_name} not registered")

    def remove_event_handler(self, event_name: str, handler):
        """Remove a previously added event handler.

        No-op if the event isn't registered or the handler was never added.

        Args:
            event_name: The name of the event the handler was added for.
            handler: The handler to remove.
        """
        if event_name in self._event_handlers:
            try:
                self._event_handlers[event_name].handlers.remove(handler)
            except ValueError:
                pass

    def _register_event_handler(
        self, event_name: str, sync: bool = False, skip_if_running: bool = False
    ):
        """Register an event handler type.

        Args:
            event_name: The name of the event type to register.
            sync: Whether this event handler will be executed in a task.
            skip_if_running: Whether to skip a call of the event while a
                handler task from an earlier call is still running, instead
                of running the handlers again alongside it. Only applies when
                ``sync`` is ``False``.
        """
        if event_name not in self._event_handlers:
            self._event_handlers[event_name] = EventHandler(
                name=event_name, handlers=[], is_sync=sync, skip_if_running=skip_if_running
            )
        else:
            logger.warning(f"{self}: event handler {event_name} already registered")

    async def _call_event_handler(self, event_name: str, *args, **kwargs):
        """Call all registered handlers for the specified event.

        Args:
            event_name: The name of the event to trigger.
            *args: Positional arguments to pass to event handlers.
            **kwargs: Keyword arguments to pass to event handlers.
        """
        if event_name not in self._event_handlers:
            return

        event_handler = self._event_handlers[event_name]
        if event_handler.skip_if_running and self._is_event_running(event_name):
            logger.debug(f"{self}: skipping {event_name}, a previous call is still running")
            return

        # Iterate over a copy, so that a handler that adds or removes handlers
        # for this event doesn't change which handlers this call runs.
        for handler in list(event_handler.handlers):
            if event_handler.is_sync:
                # Just run the handler.
                await self._run_handler(event_handler.name, handler, *args, **kwargs)
            else:
                # Create the task. Note that this is a task per each function
                # handler. Users can register to an event handler multiple
                # times.
                task = asyncio.create_task(
                    self._run_handler(event_handler.name, handler, *args, **kwargs)
                )

                # Add it to our list of event tasks.
                self._event_tasks.add((event_name, task))

                # Remove the task from the event tasks list when the task completes.
                task.add_done_callback(self._event_task_finished)

    async def _run_handler(self, event_name: str, handler, *args, **kwargs):
        """Execute all handlers for an event.

        Args:
            event_name: The event name for this handler.
            handler: The handler function to run.
            *args: Positional arguments to pass to handlers.
            **kwargs: Keyword arguments to pass to handlers.
        """
        try:
            if inspect.iscoroutinefunction(handler):
                await handler(self, *args, **kwargs)
            else:
                handler(self, *args, **kwargs)
        except Exception as e:
            tb = traceback.extract_tb(e.__traceback__)
            last = tb[-1]
            logger.error(
                f"{self}: uncaught exception in event handler '{event_name}' ({last.filename}:{last.lineno}): {e}"
            )

    def _event_task_finished(self, task: asyncio.Task):
        """Clean up completed event handler tasks.

        Args:
            task: The completed asyncio Task to remove from tracking.
        """
        tuple_to_remove = next((t for t in self._event_tasks if t[1] == task), None)
        if tuple_to_remove:
            self._event_tasks.discard(tuple_to_remove)

    def _is_event_running(self, event_name: str) -> bool:
        """Check whether a handler task for the given event is still running.

        Args:
            event_name: The name of the event to check.

        Returns:
            True if a handler task for the event hasn't finished yet.
        """
        return any(name == event_name and not task.done() for name, task in self._event_tasks)

    def __str__(self):
        """Return the string representation of this object.

        Returns:
            The object's name as its string representation.
        """
        return self.name
