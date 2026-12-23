# Copyright (c) 2016-2025 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause

from abc import ABC, abstractmethod
from dataclasses import replace
from datetime import datetime, UTC
from itertools import takewhile
from typing import Optional, Dict, Tuple, Callable


from lucupy.minimodel import ALL_SITES, Site
from scheduler.core.events.queue.events import Event, OngoingObservation
from scheduler.core.events.queue.nightly_timeline_store import NightlyTimelineStore
from scheduler.core.events.queue.scheduler_queue_client import SchedulerQueue
from scheduler.engine.params import build_params_store

from scheduler.services import logger_factory

__all__ = ['EventHandler', 'LastPlanMock']

_logger = logger_factory.create_logger(__name__)


class LastPlanMock:
    visits = []

    def get_observation(self, observationId):
        pass

    def current_visit(self):
        pass

    def resources(self):
        return []


class EventHandler(ABC):
    """
    Base class for all event handlers with dispatch pattern support.
    """

    _DISPATCH_MAP: Dict[str, Tuple[callable, callable]]

    def __init__(self, scheduler_queue: SchedulerQueue, nightly_timeline_store: Optional[NightlyTimelineStore] = None):
        """
        Args:
            scheduler_queue (SchedulerQueue): Use to send new schedule requests to the Engine.
            nightly_timeline_store (Optional[NightlyTimelineStore]): Shared store holding the
                timeline the Engine writes. Read it to check the plan in effect before deciding
                that an event deserves a new schedule.
        """
        self._DISPATCH_MAP = self._build_dispatch_map()
        self.scheduler_queue = scheduler_queue
        self.nightly_timeline_store = nightly_timeline_store

    async def _reference_time(self, site: Optional[Site] = None) -> datetime:
        """
        The current time as far as the plan is concerned.

        Every event that reaches the Engine must be stamped with this rather than the wall clock:
        the Engine turns ``event.time`` into a timeslot offset from the night's twilight, so a real
        timestamp against a simulated night lands thousands of timeslots past the night's end.
        """

        ## Temporary hack for octover tests
        # TODO: Separate the simulated time from the real time depending on how the system is configured.
        return datetime.now(UTC)

        build_params = await build_params_store.get()
        if not build_params.is_customized():
            return datetime.now(UTC)

        anchor = build_params.simulated_now
        if anchor is None:
            anchor = await self._plan_night_start(site)
            if anchor is None:
                # The engine has not recorded a night yet, so there is nothing to anchor to.
                return datetime.now(UTC)

        return anchor + (datetime.now(UTC) - build_params.set_at)

    async def _with_ongoing(self, event: Event, ongoing: Dict[Site, OngoingObservation]) -> Event:
        """
        Leave what the sites are executing alone: the new plan waits for it, and for the rest of its
        consecutive AND group. Every handler that keeps an ongoing observation goes through here, so
        they all keep the same thing.
        """
        if not ongoing:
            return event
        ongoing = {site: await self._with_rest_of_group(site, o) for site, o in ongoing.items()}
        return replace(event, ongoing_observations=ongoing)

    async def _with_rest_of_group(self, site: Site, ongoing: OngoingObservation) -> OngoingObservation:
        """
        Keep the rest of the ongoing observation's consecutive AND group in the plan.

        Its observations run back to back, so nothing new can start until the last one is done:
        executing B of group ABC, C stays where the plan in effect put it and the new plan starts
        after C. Only visits of consecutive AND groups carry a group_id.
        """
        if self.nightly_timeline_store is None:
            return ongoing
        plan = await self.nightly_timeline_store.last_plan(site)
        if plan is None:
            return ongoing

        visits = sorted(plan.visits, key=lambda v: v.start_time)
        executing = [i for i, v in enumerate(visits) if v.observation.id == ongoing.obs_id]
        if not executing:
            return ongoing
        # A partial observation can be in the plan more than once: the visit being run is the one
        # planned closest to when it started.
        idx = min(executing, key=lambda i: abs(visits[i].start_time - ongoing.start))
        group_id = getattr(visits[idx], 'group_id', None)
        if group_id is None:
            return ongoing
        rest = list(takewhile(lambda v: getattr(v, 'group_id', None) == group_id, visits[idx + 1 :]))
        if not rest:
            return ongoing

        # The planned end keeps the stitch from cutting into the rest; the ongoing one running late
        # pushes the rest back by as much.
        planned_end = rest[-1].start_time + rest[-1].time_slots * plan.time_slot_length
        pushed_end = ongoing.expected_end + sum(v.time_slots for v in rest) * plan.time_slot_length
        group_end = max(planned_end, pushed_end)
        _logger.info(
            f'{ongoing.obs_id.id} at {site.name} is part of group {getattr(visits[idx], "group_name", None) or group_id}; '
            f'keeping {", ".join(v.observation.id.id for v in rest)} until about {group_end}.'
        )
        return replace(ongoing, group_end=group_end)

    async def _plan_night_start(self, site: Optional[Site]) -> Optional[datetime]:
        """
        Evening twilight of the night the plan in effect covers.

        ``site`` is None for events raised for every site at once; any site that has a night
        recorded will do there, since both are the same night.
        """
        if self.nightly_timeline_store is None:
            return None
        sites = (site,) if site is not None else tuple(ALL_SITES)
        for candidate in sites:
            night_start = await self.nightly_timeline_store.night_start(candidate)
            if night_start is not None:
                return night_start
        return None

    @abstractmethod
    def _build_dispatch_map(self) -> Dict[str, Tuple[Callable, Callable]]:
        """
        Build and return the dispatch map for this handler.
        Returns a dict mapping subscription names to (parser, handler) tuples.

        Returns:
            Dict[str, Tuple[Callable, Callable]]: Map of sub_name -> (parser, handler)
        """
        pass

    async def handle(self, sub_name: str, raw_event: dict):
        """
        Generic handle method using the dispatch map pattern.

        Args:
            sub_name (str): The subscription name/event type
            raw_event (dict): Raw JSON event data to parse and handle
        """
        try:
            parser, handler = self._DISPATCH_MAP[sub_name]
        except KeyError:
            raise ValueError(f"Missing subscription for event source: {sub_name}")

        # Parse the raw event
        event = parser(raw_event)

        # Handle the parsed event
        await handler(event)
