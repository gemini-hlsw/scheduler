# Copyright (c) 2016-2024 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause

import asyncio
from dataclasses import dataclass
from datetime import datetime, UTC
from time import time
from typing import Dict, FrozenSet, List, Optional
from uuid import uuid4
import traceback
from .params import BuildParameters, SchedulerParameters, build_params_store, default_operation_parameters
from scheduler.core.scp.scp import SCP
from scheduler.core.builder.modes import RealtimeProfile, dispatch_with, realtime_profile
from scheduler.core.builder import Blueprints, GppBuilder
from scheduler.core.sources import Sources
from scheduler.services import logger_factory
from scheduler.services.telemetry import timed
from scheduler.services.plan_archive import PlanArchive, PlanStatus
from scheduler.core.events.queue import NightlyTimelineStore
from scheduler.core.events.queue.events import (
    Event,
    EndOfNightEvent,
    EveningTwilightEvent,
    MorningTwilightEvent,
    OnDemandScheduleEvent,
    WeatherChangeEvent,
)
from scheduler.core.events.queue.event_history import EventHistory
from scheduler.core.events.queue.plan_status import PlanStatusTracker
from scheduler.core.events.queue.scheduler_queue_client import SchedulerQueue
from scheduler.core.statscalculator import StatCalculator
from scheduler.graphql_mid.types import NewNightPlans, SNightTimelines, SRunSummary
from scheduler.graphql_mid.types import NightPlansError, PlanDecision, ProposedNightPlans
from scheduler.core.events.queue.nightchanges import NightlyTimeline
from scheduler.night_monitor.event_sources import WeatherEventSource
from .simulated_weather import NightWindow
from scheduler.services.visibility_aggregator import coordination
from lucupy.minimodel import NightIndex, VariantSnapshot, ImageQuality, CloudCover, Site, WaterVapor
from lucupy.timeutils import time2slots
from astropy.coordinates import Angle
from astropy import units as u


__all__ = ['EngineRT']

from ..core.components.ranker import DefaultRanker
from ..shared_queue import plan_response_subscribers, last_plan_responses, pending_plan_responses

_logger = logger_factory.create_logger(__name__)


@dataclass(frozen=True)
class PlanProposal:
    """
    A plan stitched onto a copy of the timeline in effect, kept until someone decides on it.
    """

    proposal_id: str
    timeline: NightlyTimeline
    collected_ids: FrozenSet
    sites: List[Site]
    response: ProposedNightPlans


class StaleProposalError(ValueError):
    """The proposal decided on is no longer the one waiting: already decided, or replaced."""


class EngineRT:
    def __init__(
        self,
        params: SchedulerParameters,
        scheduler_queue: Optional[SchedulerQueue],
        process_id: str,
        weather_source: WeatherEventSource,
        nightly_timeline_store: NightlyTimelineStore,
        event_history: Optional[EventHistory] = None,
        plan_status: Optional[PlanStatusTracker] = None,
        plan_archive: Optional[PlanArchive] = None,
        build_params: Optional[BuildParameters] = None,
        profile: Optional[RealtimeProfile] = None,
    ):
        """
        Initializes the EngineRT with the given parameters.

        Args:
            params (SchedulerParameters): Parameters for the scheduler.
            scheduler_queue (SchedulerQueue): Queue for the scheduler.
            process_id (str): Unique process ID from SchedulerProcess
            weather_source (WeatherEventSource): Source for the current weather state.
            nightly_timeline_store (NightlyTimelineStore): Shared store for the nightly timeline,
                read by the Night Monitor to know the plan currently in effect.
            event_history (Optional[EventHistory]): Where every event received is recorded for
                the UI. A private one is used if not given.
            plan_status (Optional[PlanStatusTracker]): Where the Engine says whether it is computing
                a plan, for every UI. A private one is used if not given.
            plan_archive (Optional[PlanArchive]): Where every generated plan is stored, with the
                event that triggered it. One writing to the Sight DB is used if not given.
            build_params (Optional[BuildParameters]): This engine's own build parameters, for a
                one-off run. If not given, the server's shared ones (build_params_store) are read
                at every plan, as the operation process does.
            profile (Optional[RealtimeProfile]): how this engine behaves. Defaults to the profile
                of its mode; a one-off simulation run passes SIMULATION_RUN_PROFILE.
        """
        _logger.debug("Initializing real-time engine...")
        self.params = params
        self.scheduler_queue = scheduler_queue
        self.nightly_timeline_store = nightly_timeline_store
        self.scp = None
        self.process_id = process_id
        self.weather_source = weather_source
        self.sources = Sources()
        self.start_time = time()
        self.last_run_date = None
        self.last_program_list = None
        self.event_history = event_history if event_history is not None else EventHistory()
        self.plan_status = plan_status if plan_status is not None else PlanStatusTracker()
        self.plan_archive = plan_archive if plan_archive is not None else PlanArchive()
        # A plan computed while another one is in effect waits here for decide_plan.
        self.proposal: Optional[PlanProposal] = None
        self._own_build_params = build_params
        self._profile = profile
        # With a pipeline built once: the plans each site follows now, charged as observed when
        # the site is planned again or its night ends.
        self._plans_in_effect: Dict[Site, object] = {}

    async def _build_params(self) -> BuildParameters:
        """The build parameters of the next plan: this engine's own, or the server's shared ones."""
        if self._own_build_params is not None:
            return self._own_build_params
        return await build_params_store.get()

    @property
    def profile(self) -> RealtimeProfile:
        """How this process behaves: operation and simulation differ only through this."""
        if self._profile is not None:
            return self._profile
        return realtime_profile(self.params.mode)

    def _refresh_default_night(self, build_params) -> None:
        """
        Re-derive the night to schedule, unless the operator pinned one.

        A visibility range in the build parameters is an explicit choice of night, so it
        is left alone.

        Args:
            build_params (BuildParameters): the current build parameters.
        """
        if build_params.visibility_start is not None:
            return

        current = default_operation_parameters()
        if current.start == self.params.start:
            return

        _logger.info(f"Default night rolled over: rebuilding parameters for {current.start}.")
        # Rebuilt rather than mutated so semesters, end_vis and night_indices are
        # recalculated from the new dates; everything else stays as configured.
        self.params = SchedulerParameters(
            start=current.start,
            end=current.end,
            sites=self.params.sites,
            mode=self.params.mode,
            ranker_parameters=self.params.ranker_parameters,
            semester_visibility=self.params.semester_visibility,
            num_nights_to_schedule=self.params.num_nights_to_schedule,
            programs_list=self.params.programs_list,
            use_local_visibility=self.params.use_local_visibility,
        )

    async def build(self) -> None:
        """
        Creates a Scheduler Core Pipeline based on the parameters.
        Also initialize both the Event Queue , both needed for the scheduling process.
        """
        # Create builder based in the mode to create SCP
        builder = dispatch_with(self.sources, None, self.params.mode)
        if not isinstance(builder, GppBuilder):
            raise RuntimeError("Builder must be a GppBuilder (operation or simulation) to use async build method.")

        build_params = await self._build_params()
        self._refresh_default_night(build_params)
        night_times = build_params.get_night_times()
        _logger.info(
            f"Build params: vis_start={build_params.visibility_start}, vis_end={build_params.visibility_end}, "
            f"vis_nights={build_params.visibility_nights}, night_times={night_times}"
        )

        vis_start = build_params.visibility_start or self.params.start
        vis_end = build_params.resolve_visibility_end(vis_start, self.params.end_vis)
        programs_list = build_params.program_list or self.params.programs_list

        _logger.info(
            f"Program list for this build: {len(programs_list) if programs_list else 'all programs active today'}"
        )

        with timed('scp.build_collector'):
            collector = await builder.async_build_collector(
                start=vis_start,
                end=vis_end,
                num_of_nights=self.params.num_nights_to_schedule,
                sites=self.params.sites,
                semesters=self.params.semesters,
                blueprint=Blueprints.collector,
                night_times=night_times,
                program_list=programs_list,
            )

        selector = builder.build_selector(
            collector=collector,
            num_nights_to_schedule=self.params.num_nights_to_schedule,
            blueprint=Blueprints.selector,
        )

        optimizer = builder.build_optimizer(Blueprints.optimizer)

        # Kristin's new default params
        self.params.ranker_parameters.met_power = 2.0
        self.params.ranker_parameters.vis_power = 1.5

        ranker = DefaultRanker(
            collector, self.params.night_indices, self.params.sites, params=self.params.ranker_parameters
        )

        self.scp = SCP(collector, selector, optimizer, ranker)
        _logger.info("SCP successfully built.")

    async def clear_timelines_if_needed(self) -> None:
        build_params = await self._build_params()
        if self.last_run_date != build_params.visibility_start or self.last_program_list != build_params.program_list:
            async with self.nightly_timeline_store.mutate() as nightly_timeline:
                nightly_timeline.reset()
                # No entries left, so no Collector to speak for, even if the plan after this fails.
                self.nightly_timeline_store.set_collected_observation_ids(())

        self.last_run_date = build_params.visibility_start
        self.last_program_list = build_params.program_list

    async def init_variant(self) -> None:
        """
        Initialize site variants with default values.
        If a new variant is presented via event, set to those.
        """

        _logger.info("Updating initial variants...")
        current_state = await self.weather_source.get_current_state()
        for site_state in current_state:
            # The weather service may not report water vapor: assume the worst (WV ANY).
            water_vapor = site_state.get("waterVapor")
            initial_variant = VariantSnapshot(
                iq=ImageQuality(site_state["imageQuality"]),
                cc=CloudCover(site_state["cloudCover"]),
                wv=WaterVapor(1.0 if water_vapor is None else water_vapor),
                wind_dir=Angle(site_state["windDirection"], unit=u.deg),
                wind_spd=site_state["windSpeed"] * (u.m / u.s),
            )

            _logger.info(f"Initial variant for site {site_state['site']} is {initial_variant}")
            self.scp.selector.update_site_variant(Site[site_state["site"]], initial_variant)
        _logger.info("Initial weather variants successfully updated.")

    def triggers_plan(self, event: Event) -> bool:
        """
        Whether an event gets a new plan computed.

        With ``profile.plan_only_on_request`` (operation, for now) only an operator asking for
        one does: weather, ODB, resource, twilight and idle events are still received and
        recorded, but leave the plan alone. Otherwise every event inside a night of its site
        does, the evening twilight that starts it included. One before the night only changes
        what the night starts with (a weather change, say), and nothing is planned once the
        night is over (morning twilight, end of night).
        """
        if self.profile.plan_only_on_request:
            return EngineRT.is_user_request(event)
        if isinstance(event, (MorningTwilightEvent, EndOfNightEvent)):
            return False
        if isinstance(event, EveningTwilightEvent) or event.time is None or self.scp is None:
            return True
        return self._inside_night(event)

    @staticmethod
    def is_user_request(event: Event) -> bool:
        """Whether an operator asked for this plan from the UI."""
        return isinstance(event, OnDemandScheduleEvent) and event.requested_by_user

    async def handle_event(self, event: Event):
        """
        Every event goes through here, in every mode: apply what it changes, record it, bring
        the time accounting up to date if its night is over, and compute a new plan if it
        triggers one.

        Returns:
            The new plans, or None when the event does not trigger a plan or the plans are not
            published (see RealtimeProfile.publish_plans).
        """
        if not self.profile.rebuild_on_every_plan:
            # The pipeline outlives this event, so what the event changes is kept for the
            # plans after it. A rebuilt one gets it in _compute_event_plan.
            self._apply_event_conditions(event)
        triggers_plan = self.triggers_plan(event)
        self.event_history.record(event, triggers_plan)
        if not self.profile.rebuild_on_every_plan and isinstance(event, (MorningTwilightEvent, EndOfNightEvent)):
            await self._end_night(event)
        if not triggers_plan:
            _logger.info(f"Event '{event.description}' recorded; it does not trigger a new plan.")
            return None
        return await self.compute_event_plan(event)

    async def compute_event_plan(self, event: Event):
        """Compute a new plan for the given event, gated by the aggregator interlock."""
        return await self._run_gated(event, self._compute_event_plan)

    async def prepare(self, event: Event) -> None:
        """
        Build the pipeline and read the current weather once, for a profile that does not
        rebuild it for every plan (RealtimeProfile.rebuild_on_every_plan). Call it before run().
        Gated by the aggregator interlock like a plan, since the build reads the visibility the
        aggregator writes.

        Args:
            event (Event): what asked for the run, recorded in the event history.
        """
        self.event_history.record(event, True)

        async def build_once(_event: Event) -> None:
            await self.build()
            await self.clear_timelines_if_needed()
            await self.init_variant()
            self._plans_in_effect = {}

        await self._run_gated(event, build_once)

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
        archive with the event that asked for them. Read once a run that does not publish its
        plans (RealtimeProfile.publish_plans) is over.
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

    async def _run_gated(self, event: Event, compute):
        """
        Run ``compute(event)``, gated by the aggregator interlock.

        Hard interlock: we never create a plan while the visibility aggregator is
        running, blocking until it finishes (it only starts when no night is being
        executed). We then publish that a plan computation is in progress so a
        cron tick won't begin aggregating concurrently, and clear it when done.
        """
        # Told to every UI, not only the one that asked: a plan can be triggered by another
        # browser or by an event.
        self.plan_status.waiting(event)
        error: Optional[str] = None
        try:
            await coordination.wait_until_aggregator_idle()
            await coordination.signal_plan_in_progress(
                holder=self.process_id,
                detail={"event": str(event.description)},
            )
            self.plan_status.computing(event)
            # Timed because nothing else measures it: without this there is no way to notice
            # plans getting slower until something downstream times out.
            try:
                with timed('engine.plan') as plan:
                    plans = await compute(event)
            except Exception:
                # `plan.elapsed` is already set: `timed` fills it in its own finally, which
                # runs before the exception reaches us here.
                _logger.warning(f"Plan for '{event.description}' failed after {plan.elapsed:.1f}s.")
                raise
            else:
                _logger.info(f"Plan for '{event.description}' computed in {plan.elapsed:.1f}s.")
                return plans
            finally:
                await coordination.signal_plan_done()
        except BaseException as e:
            # BaseException so a cancelled plan does not leave every UI showing it as running.
            error = str(e) or type(e).__name__
            raise
        finally:
            self.plan_status.finished(error)

    async def _compute_event_start_timeslot(self, event: Event, night_idx: NightIndex = NightIndex(0)):
        """
        Compute the start timeslot for the given event.
        The start timeslot for each site should be:
        - The event time if happens after the twilight and after the custom start
        - The custom start if defined and happens after the twilight
        - The twilight timeslot
        Pushed to the expected end of the observation the site was executing when the event
        happened, if later, so the plan lets it finish.

        Args:
            event (Event): The event to compute the start timeslot for.
            night_idx (NightIndex): the night planned. The operation process always plans night 0.

        Returns:
            Timeslot: The start timeslot for the event, as {site: {night_idx: timeslot}}.
        """
        start_timeslot = {}
        async with self.nightly_timeline_store.mutate() as nightly_timeline:
            for site in self.params.sites:
                night_start, night_end = self.scp.collector.get_night_length(site, night_idx)
                nightly_timeline.set_night_length(night_idx, site, night_start, night_end)
                nightly_timeline.set_twilights(night_idx, site, *self.scp.collector.get_twilights(site, night_idx))
                nightly_timeline.set_custom_night_times(
                    night_idx, site, *self.scp.collector.get_custom_night_times(site, night_idx)
                )

                time_slot_length = self.scp.collector.time_slot_length.to_datetime()
                event_timeslot = event.to_timeslot_idx(night_start, time_slot_length)

                ongoing = event.ongoing_observations.get(site)
                if ongoing is not None:
                    end_timeslot = time2slots(time_slot_length, ongoing.expected_end - night_start)
                    if end_timeslot > event_timeslot:
                        _logger.info(
                            f"{site.name} is executing {ongoing.obs_id.id} until about {ongoing.expected_end}; "
                            f"the plan starts once it finishes."
                        )
                        event_timeslot = end_timeslot

                _logger.info(
                    f"Computing plan for site {site.name} starting on timeslot: {event_timeslot if event_timeslot > 0 else 0}, "
                    f"night_start={night_start}, event_time={event.time}"
                )
                start_timeslot[site] = {night_idx: event_timeslot if event_timeslot > 0 else 0}

        return start_timeslot

    def _drop_pseudo_time_accounting(self, plans) -> None:
        """
        Point every visit back at the Collector's observation, as the ODB has it.

        GreedyMax charges what it schedules as if it had already run (`_charge_time`: status
        ONGOING or OBSERVED, atoms used, observed and passed) on the Selector's working copies,
        and the plan keeps those copies. Stored as they are, no planned observation is ever READY,
        so the Night Monitor's checks against the plan never match. Nothing between here and the
        published plan (stitching, stats, the UI payload) reads the charged values.

        Args:
            plans (Plans): the plans just computed; their visits are updated in place.
        """
        collector = self.scp.collector
        for plan in plans.plans.values():
            for visit in plan.visits:
                original = collector.get_observation(visit.observation.id)
                if original is None:
                    _logger.warning(
                        f"Observation {visit.observation.id.id} is planned but not in the "
                        f"Collector; the plan keeps its charged copy."
                    )
                    continue
                visit.observation = original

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

    def _event_sites(self, event: Event) -> FrozenSet[Site]:
        """The sites an event plans: its own, or every site for an event with none."""
        if event.site is not None and event.site in self.params.sites:
            return frozenset({event.site})
        return frozenset(self.params.sites)

    def _night_of(self, event: Event, sites: FrozenSet[Site]) -> NightIndex:
        """
        The night an event plans: the first of the pipeline's nights not over at the event's
        time at its sites. A pipeline of one night (operation builds tonight's for every plan)
        always plans that one.
        """
        nights = sorted(self.params.night_indices)
        if len(nights) <= 1 or event.time is None:
            return NightIndex(nights[0] if nights else 0)
        collector = self.scp.collector
        for night_idx in nights:
            if any(event.time < collector.get_night_length(site, night_idx)[1] for site in sites):
                return night_idx
        return nights[-1]

    def _inside_night(self, event: Event) -> bool:
        """Whether the event happens after the start and before the end of a night of its sites."""
        collector = self.scp.collector
        return any(
            start < event.time < end
            for site in self._event_sites(event)
            for start, end in (collector.get_night_length(site, n) for n in self.params.night_indices)
        )

    def _apply_event_conditions(self, event: Event) -> None:
        """What an event changes in the pipeline's state: a weather change, its site's conditions."""
        if self.scp is None:
            return
        if isinstance(event, WeatherChangeEvent) and event.site in self.params.sites:
            self.scp.selector.update_site_variant(event.site, event.variant_change)

    async def _end_night(self, event: Event) -> None:
        """
        A night is over, at the event's site (morning twilight) or at every site (end of night):
        what is left of each site's plan is charged as observed.
        """
        if isinstance(event, MorningTwilightEvent):
            sites = self._event_sites(event)
        else:
            # Only plans of nights already over: a site may have started its next one.
            collector = self.scp.collector
            sites = frozenset(
                site
                for site, plans in self._plans_in_effect.items()
                if event.time is None or collector.get_night_length(site, plans.night_idx)[1] <= event.time
            )
        for site in sites:
            plans = self._plans_in_effect.pop(site, None)
            if plans is not None:
                await asyncio.to_thread(self._charge, plans, site)

    def _plan(self, start_timeslot, ongoing, night_idx: NightIndex, sites: FrozenSet[Site]):
        """
        Plan a night from ``start_timeslot``. Blocking: run it in a thread.

        With a pipeline built once, each site's plan in effect is charged first, as observed up
        to where the new plan takes over, so the new plan only sees what is left.
        """
        if not self.profile.rebuild_on_every_plan:
            for site in sites:
                previous = self._plans_in_effect.get(site)
                if previous is not None:
                    # From an earlier night still in effect (no night end reached it): all of it.
                    end = start_timeslot[site][night_idx] if previous.night_idx == night_idx else None
                    self._charge(previous, site, end)
        plans = self.scp.run_rt(start_timeslot, ongoing, night_idx=night_idx)
        self._drop_pseudo_time_accounting(plans)
        if not self.profile.rebuild_on_every_plan:
            for site in sites:
                self._plans_in_effect[site] = plans
        return plans

    async def _compute_event_plan(self, event: Event):
        """
        Compute a new plan based on the given event.

        Args:
            event (Event): The event to compute the plan for.
        Returns:
            NewPlansRT: The new plan for the event.
        """
        if self.profile.rebuild_on_every_plan:
            await self.build()
            await self.clear_timelines_if_needed()
            await self.init_variant()
            # A weather change event says what the service may not have caught up with yet.
            self._apply_event_conditions(event)

        sites = self._event_sites(event)
        night_idx = self._night_of(event, sites)
        start_timeslot = await self._compute_event_start_timeslot(event, night_idx)

        # Done as of their expected end, so the plan that starts then does not schedule them again.
        ongoing = {o.obs_id: o.expected_end for o in event.ongoing_observations.values()}
        plans = await asyncio.to_thread(self._plan, start_timeslot, ongoing, night_idx, sites)

        # The start timeslot section above already released the lock, so the Night Monitor
        # readers are only blocked while the timeline is actually being updated.
        async with self.nightly_timeline_store.mutate() as live_timeline:
            # The night's first plan has nothing to be compared with, so it takes effect at
            # once. Any later one is stitched onto a copy and only proposed: the plan in
            # effect, the one the Night Monitor watches, changes when someone accepts it.
            propose = self.profile.propose_replans and self.nightly_timeline_store.plan_in_effect()
            nightly_timeline = self.nightly_timeline_store.copy_timeline() if propose else live_timeline
            # Only the event's sites follow the new plan; the others keep theirs.
            for site in sorted(sites, key=lambda s: s.name):
                nightly_timeline.add(night_idx, site, start_timeslot[site][night_idx], event, plans.plans[site])
                nightly_timeline.calculate_time_losses(night_idx, site)
            if not self.profile.publish_plans:
                # Kept in the timeline for night_plans: nothing to tell anyone yet.
                return None
            # So the Night Monitor can tell an edit to an observation the plan passed over from a new one.
            collected_ids = frozenset(self.scp.collector.get_observation_ids())
            if not propose:
                self.nightly_timeline_store.set_collected_observation_ids(collected_ids)
            run_summary = StatCalculator.calculate_stitched_timeline_stats(
                nightly_timeline, self.params.night_indices, self.params.sites, self.scp.collector, self.scp.ranker
            )
            s_timelines = SNightTimelines.from_computed_stitched_timelines(
                nightly_timeline, self.scp.collector.get_program
            )
        s_plan_summary = SRunSummary.from_computed_run_summary(run_summary)

        if propose:
            response = ProposedNightPlans(
                proposal_id=uuid4().hex, night_plans=s_timelines, plans_summary=s_plan_summary
            )
            # A newer proposal replaces one still waiting.
            replaced = self.proposal
            self.proposal = PlanProposal(
                proposal_id=response.proposal_id,
                timeline=nightly_timeline,
                collected_ids=collected_ids,
                sites=list(self.params.sites),
                response=response,
            )
            # Set together with the proposal, so a reloaded UI never gets one already decided.
            pending_plan_responses[self.process_id] = response
            self.plan_archive.record_plan(event, response, PlanStatus.PROPOSED, response.proposal_id)
            if replaced is not None:
                self.plan_archive.record_superseded(replaced.proposal_id)
            return response

        self._expire_proposal()
        # Outside the mutate block on purpose: a listener reads the plan back, and the store's
        # lock is not reentrant.
        for site in self.params.sites:
            await self.nightly_timeline_store.plan_published(site)

        response = NewNightPlans(night_plans=s_timelines, plans_summary=s_plan_summary)
        self.plan_archive.record_plan(event, response, PlanStatus.IN_EFFECT)
        return response

    async def _broadcast(self, response) -> None:
        for q in plan_response_subscribers.get(self.process_id, set()):
            await q.put(response)

    def _drop_proposal(self) -> None:
        self.proposal = None
        pending_plan_responses.pop(self.process_id, None)

    def _expire_proposal(self) -> None:
        """Drop the proposal waiting, if any, without a decision: the night ended or a plan failed."""
        if self.proposal is not None:
            self.plan_archive.record_expired(self.proposal.proposal_id)
        self._drop_proposal()

    async def decide_plan(self, proposal_id: str, accept: bool, decided_by: str) -> PlanDecision:
        """
        Accept or discard the proposed plan for every UI.

        Accepting puts the proposal's timeline in effect, so the Night Monitor watches it, the
        next plan is stitched onto it and a reloaded UI gets it. Discarding keeps the plan in
        effect as it was.

        Raises:
            StaleProposalError: the proposal is not the one waiting any more: someone else
                decided on it, a newer plan replaced it, or the night ended.
        """
        proposal = self.proposal
        if proposal is None or proposal.proposal_id != proposal_id:
            raise StaleProposalError(
                "This plan is no longer waiting for a decision: it was already accepted or "
                "discarded, or a newer plan replaced it."
            )
        # Taken before the first await, so a second decision on the same proposal fails.
        self._drop_proposal()

        if accept:
            await self.nightly_timeline_store.replace(proposal.timeline, proposal.collected_ids)
            last_plan_responses[self.process_id] = NewNightPlans(
                night_plans=proposal.response.night_plans, plans_summary=proposal.response.plans_summary
            )
            for site in proposal.sites:
                await self.nightly_timeline_store.plan_published(site)

        _logger.info(f"Plan {proposal_id} {'accepted' if accept else 'discarded'} by {decided_by}.")
        self.plan_archive.record_decision(proposal_id, accept, decided_by, datetime.now(UTC))
        decision = PlanDecision(proposal_id=proposal_id, accepted=accept, decided_by=decided_by)
        await self._broadcast(decision)
        return decision

    async def run(self):
        """
        Consume the events of the queue one at a time, in every mode: each goes through
        handle_event, and a plan it gets is published (RealtimeProfile.publish_plans). Operation
        waits for events as they come; a simulation run's queue holds all of them from the start
        and the loop stops once it is empty (RealtimeProfile.stop_when_idle).
        """
        if not self.profile.rebuild_on_every_plan and self.scp is None:
            raise RuntimeError('The pipeline is built once for this engine: call prepare() before run().')
        try:
            # Run the event loop while still in the same night
            while True:
                if self.profile.stop_when_idle and self.scheduler_queue.empty():
                    _logger.info("No events left in the queue: the run is over.")
                    break
                try:
                    # Wait for the next event
                    event, plan = await self.scheduler_queue.consume_events(self.handle_event)
                    _logger.debug(f"Received scheduler event: {event}")

                    # Check if we have reached the end of the night
                    if isinstance(event, EndOfNightEvent):
                        if self.profile.publish_plans:
                            # The night is over, so its timeline must not be served as the plan
                            # in effect to whatever runs next.
                            await self.nightly_timeline_store.reset()
                            last_plan_responses.pop(self.process_id, None)
                            self._expire_proposal()
                        if self.profile.continue_after_night_end:
                            # The NightTracker has already moved on to the next night, so keep
                            # consuming its events instead of leaving it unplanned.
                            _logger.info("Night end event received, waiting for the next night.")
                            continue
                        _logger.info("Night end event received, ending night scheduling loop.")
                        break
                    if plan is None:
                        continue
                    # Plan is already computed by the callback in consume_events.
                    # Kept before publishing, so a UI subscribing meanwhile gets it either way.
                    # A failed plan is not kept: the last good one is still the plan in effect.
                    # A proposal is kept for new subscribers by _compute_event_plan.
                    if not isinstance(plan, ProposedNightPlans):
                        last_plan_responses[self.process_id] = plan
                    await self._broadcast(plan)

                except Exception as e:
                    if not self.profile.publish_plans:
                        # Nobody to tell but the caller, and the run is wrong from here on.
                        raise
                    traceback.print_exc()
                    _logger.error(f"Error in scheduler process: {e}")
                    # The UIs drop a proposal on an error, so the server does too.
                    self._expire_proposal()
                    await self._broadcast(NightPlansError(error=str(e)))

        except asyncio.CancelledError:
            _logger.info("Scheduler process was cancelled.")

        except Exception as e:
            _logger.error(f"Error in scheduler process: {e}")
            raise
