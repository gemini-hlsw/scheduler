# Copyright (c) 2016-2026 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
"""
Simulating more than one night with the operation engine, which only knows one.
"""

from typing import Dict, List, Sequence

from lucupy.minimodel import NightIndex

from scheduler.core.events.queue.events import Event
from scheduler.core.events.queue.scheduler_queue_client import SchedulerQueue
from scheduler.graphql_mid.types import NewNightPlans
from scheduler.services import logger_factory

from .engineRT import EngineRT
from .simulated_weather import WeatherChange, WeatherChangeKind, assign_weather_changes
from .simulation_events import simulation_night_events

__all__ = ['MultiNightManager']

_logger = logger_factory.create_logger(__name__)


class MultiNightManager:
    """
    Runs an engine night after night, as the operation process would if it lived through them.

    The engine is the operation one, for one night: it takes the night's events off its queue
    one at a time, computes a plan for each event its rules say needs one and sends it to its
    subscribers at once, and returns at the end of the night (an engine of
    SIMULATION_RUN_PROFILE). The manager builds the engine's pipeline once for every night,
    then, for each night in turn, fills the queue with that night's events (simulation_night_events),
    lets the engine run to the end of the night, and moves on to the next. Each night is
    planned from what the previous ones left, because the engine charges every plan it gives
    up with time accounting.
    """

    def __init__(self, engine: EngineRT, queue: SchedulerQueue):
        """
        Args:
            engine (EngineRT): the engine, of a profile that does not continue after the end of
                the night, reading its events from ``queue``.
            queue (SchedulerQueue): the engine's queue, ordered by time.
        """
        if engine.profile.continue_after_night_end:
            raise ValueError('The engine must return at the end of the night for the manager to start the next.')
        self.engine = engine
        self.queue = queue

    async def run(self, event: Event, weather_changes: Sequence[WeatherChange] = ()) -> NewNightPlans:
        """
        Simulate every night of the engine's parameters.

        Args:
            event (Event): what asked for the run.
            weather_changes (Sequence[WeatherChange]): the run's weather. A change before a night
                sets the conditions the night starts with, one during a night is a weather change
                event of that night, and one outside the run's nights is ignored (see
                assign_weather_changes).

        Returns:
            NewNightPlans: every night's plans, with their summary, once all are simulated.
        """
        engine = self.engine
        await engine.prepare(event)

        windows = engine.night_windows()
        changes: Dict[NightIndex, List[WeatherChange]] = {}
        for assigned in assign_weather_changes(weather_changes, windows):
            if assigned.kind is WeatherChangeKind.IGNORED:
                _logger.info(
                    f'Weather change at {assigned.change.site.name}, {assigned.change.time} ignored: {assigned.note}'
                )
            else:
                changes.setdefault(assigned.night_idx, []).append(assigned.change)

        nights = sorted(engine.params.night_indices)
        for night_idx in nights:
            engine.start_night(night_idx)
            night_events = simulation_night_events(
                [w for w in windows if w.night_idx == night_idx], changes.get(night_idx, [])
            )
            for night_event in night_events:
                await self.queue.add_schedule_event(night_event)
            _logger.info(f'Night {night_idx + 1} of {len(nights)}: {len(night_events)} events queued.')
            # Returns once the night's end of night event is handled.
            await engine.run()
            _logger.info(f'Night {night_idx + 1} of {len(nights)} simulated.')

        return await engine.night_plans(event)
