# Copyright (c) 2016-2025 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause

import asyncio
from datetime import datetime, timedelta
from typing import FrozenSet

from lucupy.minimodel.site import Site

from scheduler.clients.gpp import gpp
from scheduler.core.events.queue.nightly_timeline_store import NightlyTimelineStore
from scheduler.core.events.queue.scheduler_queue_client import SchedulerQueue
from scheduler.night_monitor import EventListener, EventConsumer
from scheduler.night_monitor.execution_tracker import ExecutionTracker
from scheduler.night_monitor.night_tracker import NightTracker
from scheduler.services.loop_monitor import LoopMonitor

from scheduler.services import logger_factory

_logger = logger_factory.create_logger(__name__)

__all__ = ['NightMonitor']


class NightMonitor:
    """
    Tracks all the events that can happened throughout the night from different sources.

    Attributes:
        event_queue (asyncio.Queue): Queue to hold the events received from different subscriptions.
        scheduler_queue (SchedulerQueue): Client to interact with the Scheduler Queue that commands new schedules.
        listener (EventListener): Event listener handles all subscriptions connections and messages.
        consumer (EventConsumer): Event Consumer that receives serialized events from subscriptions.
        nightly_timeline_store (NightlyTimelineStore): Shared store holding the timeline the engine
            writes, so handlers can check the plan in effect before requesting a new schedule.
        execution_tracker (ExecutionTracker): Knows what each site is executing, so the ODB handler's plans
            wait for it to finish.

        _shutdown_event (asyncio.Event): Signals shutting down for all subcomponents.
        _listener_task (asyncio.Task): Holds the Event listener process.
        _consumer_task (asyncio.Task): Holds the Event Consumer process.
        _execution_tracker_task (asyncio.Task): Holds the Execution Tracker subscription.

    """

    def __init__(
        self,
        night: datetime,
        sites: FrozenSet[Site],
        scheduler_queue: SchedulerQueue,
        nightly_timeline_store: NightlyTimelineStore,
        real_time_events: bool = True,
    ):
        """
        Args:
            real_time_events: Queue each night event when its time comes (True), or all at once
                (False). See RealtimeProfile.real_time_events.
        """
        _logger.debug("Initializing Night Monitor...")
        # The shared queue for events
        self.event_queue = asyncio.Queue()
        self.scheduler_queue = scheduler_queue
        self.nightly_timeline_store = nightly_timeline_store

        self._shutdown_event = asyncio.Event()

        # There should be multiple connections depending on the service
        # even if there is only one client instance
        client = gpp.client
        self.listener = EventListener(client, self.event_queue, self._shutdown_event)
        self.execution_tracker = ExecutionTracker()
        self.consumer = EventConsumer(
            self.event_queue,
            self._shutdown_event,
            self.scheduler_queue,
            self.nightly_timeline_store,
            self.execution_tracker,
        )
        self.night_tracker = NightTracker(night + timedelta(days=1), sites, scheduler_queue, real_time_events)
        # Watches the loop the subscriptions depend on.
        self.loop_monitor = LoopMonitor()

        self._listener_task: asyncio.Task | None = None
        self._consumer_task: asyncio.Task | None = None
        self._night_tracker_task: asyncio.Task | None = None
        self._execution_tracker_task: asyncio.Task | None = None

    def get_weather_source(self):
        """
        Returns the source for the Night Monitor.
        """
        return self.listener._sources[1]

    async def start(self):
        """
        Start the tasks for each subcomponent in the Night Monitor.
        """
        self.loop_monitor.start()
        self._listener_task = asyncio.create_task(self.listener.listen())
        self._consumer_task = asyncio.create_task(self.consumer.consume())
        self._night_tracker_task = asyncio.create_task(self.night_tracker.start_tracking())
        self._execution_tracker_task = asyncio.create_task(self.execution_tracker.start())

    async def shutdown(self, drain_queue: bool = True):
        """Signals the shutdown of the subcomponents and the Night monitor itself.

        Args:
            drain_queue (bool): If True, the event queue is drained. Defaults to True.
        """
        _logger.info("Shutting down the Night Monitor.")
        self._shutdown_event.set()
        # Reports the worst stall of the night, which is the number to watch.
        await self.loop_monitor.stop()

        # Clean listener; the night and execution trackers have no shutdown_event of their own,
        # so they must be cancelled explicitly too.
        if self._listener_task:
            self._listener_task.cancel()
        if self._night_tracker_task:
            self._night_tracker_task.cancel()
        if self._execution_tracker_task:
            self._execution_tracker_task.cancel()

        # Wait for the task to end briefly
        tasks = []
        if self._listener_task:
            tasks.append(self._listener_task)
        if self._consumer_task:
            tasks.append(self._consumer_task)
        if self._night_tracker_task:
            tasks.append(self._night_tracker_task)
        if self._execution_tracker_task:
            tasks.append(self._execution_tracker_task)

        if tasks:
            done, pending = await asyncio.wait(tasks, timeout=1.0)

            # Force cancel any still-pending tasks
            for task in pending:
                _logger.info(f"Force cancelling pending task: {task.get_name()}")
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    _logger.error(f"Task {task.get_name()} cancelled during shutdown.")
                    pass
        await self.execution_tracker.stop()
        # drain the event_queue
        if drain_queue and not self.event_queue.empty():
            try:
                await asyncio.wait_for(self.event_queue.join(), timeout=2.0)
            except asyncio.TimeoutError:
                _logger.warning(f"Queue drain timed out, {self.event_queue.qsize()} items remaining")

        _logger.info("Shutdown complete")
