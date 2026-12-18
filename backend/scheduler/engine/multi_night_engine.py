# Copyright (c) 2016-2026 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
"""
The simulation engine: the real-time core, planning one night of a multi-night run at a time.
"""

import asyncio
from typing import Callable, Dict, FrozenSet, List, Optional, Tuple

from lucupy.minimodel import NightIndex, ObservationID, Site

from scheduler.core.events.queue.events import EndOfNightEvent, Event, MorningTwilightEvent
from scheduler.core.statscalculator import StatCalculator
from scheduler.graphql_mid.types import NewNightPlans, SNightTimelines, SRunSummary
from scheduler.services.plan_archive import PlanStatus

from .engineRT import EngineRT
from scheduler.services.environment import NightWindow

__all__ = ['MultiNightEngine']


class MultiNightEngine(EngineRT):
    """
    The engine of a simulation run, driven night by night by a MultiNightManager.

    - The pipeline is built once for every night of the run (prepare), and the weather is read
      once; weather change events change it from then on.
    - Every event inside a night of its site plans.
    - Each plan takes effect at once. The plan it replaces is charged with time accounting as
      if observed up to where the new one takes over, and a site's last plan of the night when
      the night ends, so each plan only sees what is left.
    - The timeline is kept from night to night, so every plan sent carries the nights before it.
    - Nothing is archived while the run goes on: the run is, once, at its end (night_plans).
    - At the end of the night the loop returns, for the manager to start the next night.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # The plans each site follows now, charged as observed when the site is planned again
        # or its night ends.
        self._plans_in_effect: Dict[Site, object] = {}
        self._clear_pending_plan()

    def _clear_pending_plan(self) -> None:
        # The plan being computed, with its sites: in effect only once it is in the timeline
        # (_plan_took_effect).
        self._pending_plan: Optional[Tuple[FrozenSet[Site], object]] = None
        # Each undoes the charge of a plan the pending one replaces, should it fail (_plan_failed).
        self._undo_charges: List[Callable[[], None]] = []

    async def prepare(self, event: Event) -> None:
        """
        Build the pipeline and read the current weather, once for the whole run. Call it before
        run(). Gated by the aggregator interlock like a plan, since the build reads the
        visibility the aggregator writes.

        Args:
            event (Event): what asked for the run, recorded in the event history.
        """
        self.event_history.record(event, True)

        async def build_once(_event: Event) -> None:
            await self.build()
            await self.clear_timelines_if_needed()
            await self.init_variant()
            self._plans_in_effect = {}
            self._clear_pending_plan()

        await self._run_gated(event, build_once)

    def start_night(self, night_idx: NightIndex) -> None:
        """Plan this night of the pipeline from now on (see MultiNightManager)."""
        self.current_night = NightIndex(night_idx)

    def night_windows(self) -> List[NightWindow]:
        """Every site's nights in the built pipeline, as the Collector has them."""
        collector = self.scp.collector
        return [
            NightWindow(night_idx, site, *collector.get_night_length(site, night_idx))
            for site in self.params.sites
            for night_idx in sorted(self.params.night_indices)
        ]

    async def night_plans(self, event: Event) -> NewNightPlans:
        """
        The plans of every night in the engine's timeline, with their summary, kept in the plan
        archive with the event that asked for them: what a multi-night run ends with.
        """
        collector = self.scp.collector
        async with self.nightly_timeline_store.mutate() as nightly_timeline:
            run_summary = StatCalculator.calculate_stitched_timeline_stats(
                nightly_timeline, self.params.night_indices, self.params.sites, collector, self.scp.ranker
            )
            s_timelines = SNightTimelines.from_computed_stitched_timelines(nightly_timeline, collector.get_program)
        response = NewNightPlans(
            night_plans=s_timelines, plans_summary=SRunSummary.from_computed_run_summary(run_summary)
        )
        self.plan_archive.record_plan(event, response, PlanStatus.IN_EFFECT)
        return response

    async def run(self):
        """Run one night: the events of the queue up to its end of night (see EngineRT.run)."""
        if self.scp is None:
            raise RuntimeError('The pipeline is built once for this engine: call prepare() before run().')
        await super().run()

    async def _event_received(self, event: Event) -> None:
        # The pipeline outlives this event, so what the event changes is kept for the plans
        # after it.
        self._apply_event_conditions(event)
        if isinstance(event, (MorningTwilightEvent, EndOfNightEvent)):
            await self._end_night(event)

    async def _prepare_plan(self, event: Event) -> None:
        # Built once, by prepare.
        pass

    async def _night_ended(self, event: EndOfNightEvent) -> bool:
        # The manager starts the next night.
        return False

    def _plan(
        self,
        start_timeslot,
        ongoing,
        night_idx: NightIndex,
        sites: FrozenSet[Site],
        group_kept: FrozenSet[ObservationID] = frozenset(),
    ):
        """
        Each site's plan in effect is charged first, as observed up to where the new plan takes
        over, so the new plan only sees what is left. The new plan is only in effect once it is
        in the timeline (_plan_took_effect). Until then the charges can be undone: if the plan
        fails, the old plan stays in effect, uncharged, and is charged in full when the night
        ends, as the timeline still shows it (_plan_failed).
        """
        self._clear_pending_plan()
        for site in sites:
            previous = self._plans_in_effect.get(site)
            if previous is not None:
                # From an earlier night still in effect (no night end reached it): all of it.
                end = start_timeslot[site][night_idx] if previous.night_idx == night_idx else None
                self._undo_charges.append(self.scp.collector.accounting_snapshot(previous, site))
                self._charge(previous, site, end)
        plans = super()._plan(start_timeslot, ongoing, night_idx, sites, group_kept)
        self._pending_plan = (sites, plans)
        return plans

    def _plan_took_effect(self, event: Event, response: NewNightPlans) -> None:
        # Nothing archived: the run is, once, at its end (night_plans).
        if self._pending_plan is not None:
            sites, plans = self._pending_plan
            for site in sites:
                self._plans_in_effect[site] = plans
        self._clear_pending_plan()

    def _plan_failed(self) -> None:
        # Latest first, so each puts back the state the one before it saved.
        for undo in reversed(self._undo_charges):
            undo()
        self._clear_pending_plan()

    async def _end_night(self, event: Event) -> None:
        """
        A night is over, at the event's site (morning twilight) or at every site (end of night):
        what is left of each site's plan is charged as observed.
        """
        if isinstance(event, MorningTwilightEvent):
            sites = self._event_sites(event)
        else:
            sites = frozenset(self._plans_in_effect)
        for site in sites:
            plans = self._plans_in_effect.pop(site, None)
            if plans is not None:
                await asyncio.to_thread(self._charge, plans, site)

    def _charge(self, plans, site: Site, end_timeslot: Optional[int] = None) -> None:
        """
        Time accounting for a site's plan, as if its visits had been observed, as the batch Engine
        does: the Collector marks the atoms done, the observations observed (or partly) and the
        time used by their programs, so the next plan's selection only sees what is left.

        Args:
            plans (Plans): the plans holding the site's plan, already pointing at the Collector's
                observations.
            site (Site): the site charged.
            end_timeslot (Optional[int]): charge up to this timeslot only (a visit running then
                is charged in part), because a new plan takes over from it. None: the whole night.
        """
        collector = self.scp.collector
        collector.time_accountant.set_current(site, plans.night_idx)
        collector.time_accountant.clear_all_dirty()
        bounds = {site: end_timeslot} if end_timeslot is not None else None
        collector.time_accounting(plans=plans, sites=frozenset({site}), end_timeslot_bounds=bounds)
