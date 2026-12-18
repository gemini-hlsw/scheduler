# Copyright (c) 2016-2026 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause

import asyncio
import inspect
import itertools
from abc import ABC, abstractmethod
from datetime import datetime, UTC
from typing import Callable, Iterable

from scheduler.graphql_mid.types import NewPlansRT
from scheduler.services import logger_factory
from scheduler.core.events.queue import Event

__all__ = ["EventHandlingError", "SchedulerQueue", "RealTimeSchedulerQueue", "MultiNightSchedulerQueue"]

_logger = logger_factory.create_logger(__name__)


class EventHandlingError(Exception):
    """
    The callback of ``consume_events`` failed for an event already taken off the queue.

    It carries the event, so the consumer still knows what it took: an end of night that
    failed must still end the night. The callback's error is its ``__cause__``, and its message
    this one's.
    """

    def __init__(self, event: Event, cause: Exception):
        super().__init__(str(cause))
        self.event = event


class SchedulerQueue(ABC):
    """
    The queue of events the engine plans from, common to every mode.

    Event sources add events with ``add_schedule_event``; the engine takes them off one at a
    time with ``consume_events``. Subclasses decide in which order events come out:
    RealTimeSchedulerQueue as they arrive (operation), MultiNightSchedulerQueue by their time
    (simulation).
    """

    def __init__(self):
        self._queue: asyncio.Queue = self._make_queue()

    @abstractmethod
    def _make_queue(self) -> asyncio.Queue:
        """The underlying asyncio queue."""

    @abstractmethod
    def _put(self, event: Event) -> None:
        """Put ``event`` in the underlying queue, in whatever form ``_unwrap`` reads back."""

    @abstractmethod
    def _unwrap(self, item) -> Event:
        """The event in an item taken from the underlying queue."""

    def empty(self) -> bool:
        """Whether no event is waiting."""
        return self._queue.empty()

    async def get(self) -> Event:
        """Wait for the next event and take it off the queue."""
        return self._unwrap(await self._queue.get())

    async def add_schedule_event(self, event: Event):
        """
        Publishes a scheduler event to the queue.

        Args:
            event: The event that triggered the scheduler event.
        """
        if event is None:
            _logger.error("Attempted to add a None event to the scheduler queue. Event will be ignored.")
            return
        self._put(event)
        _logger.info(f"Sent Scheduler event: {event.description} ")

    async def consume_events(self, callback: Callable[[Event], NewPlansRT]):
        """
        Takes the next event off the queue and hands it to ``callback``.

        Args:
            callback: Function (sync or async) to process the event.

        Returns:
            The event and what the callback returned for it.

        Raises:
            EventHandlingError: the callback failed; it holds the event.
        """

        event = await self.get()
        try:
            _logger.info(f"Received Scheduler event: {event.description} at {event.time} ")

            # Call the user's callback
            result = None
            if callback is not None:
                if inspect.iscoroutinefunction(callback):
                    result = await callback(event)
                else:
                    result = callback(event)
                _logger.info("Callback executed successfully")
            else:
                raise ValueError('No callback function provided')

            return event, result

        except Exception as e:
            _logger.error(f"Error trying to consume event {event.description}: {e}")
            raise EventHandlingError(event, e) from e

    async def close(self):
        """
        Closes the connection gracefully.
        """
        while not self._queue.empty():
            try:
                _ = self._queue.get_nowait()
                self._queue.task_done()
            except asyncio.QueueEmpty:
                break


class RealTimeSchedulerQueue(SchedulerQueue):
    """
    The operation queue: events come out in the order they arrive, as the Night Monitor and
    the UI send them while the night goes on.
    """

    def _make_queue(self) -> asyncio.Queue:
        return asyncio.Queue()

    def _put(self, event: Event) -> None:
        self._queue.put_nowait(event)

    def _unwrap(self, item) -> Event:
        return item


class MultiNightSchedulerQueue(SchedulerQueue):
    """
    The simulation queue: events are added ahead of time, a whole night at once, and come out
    by their time, as they would happen; at the same time, in the order they were added. An
    event with no time means now: it comes out before any event still to come.
    """

    _NOW = datetime.min.replace(tzinfo=UTC)

    def __init__(self):
        self._added = itertools.count()
        super().__init__()

    def _make_queue(self) -> asyncio.Queue:
        return asyncio.PriorityQueue()

    def _put(self, event: Event) -> None:
        when = event.time if event.time is not None else self._NOW
        self._queue.put_nowait((when, next(self._added), event))

    def _unwrap(self, item) -> Event:
        return item[-1]

    async def add_schedule_events(self, events: Iterable[Event]) -> None:
        """Add several events at once, such as all of a night's."""
        for event in events:
            await self.add_schedule_event(event)
