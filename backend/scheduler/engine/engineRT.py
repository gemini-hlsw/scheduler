# Copyright (c) 2016-2024 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
"""
The real-time engine core, shared by every mode.

EngineRT takes events off its queue one at a time, decides which ones need a new plan, computes
each plan and sends it to the process's subscribers. Operation (RealTimeEngine, in
realtime_engine.py) and a multi-night simulation run (MultiNightEngine, in multi_night_engine.py)
run this same loop; they only fill in the hooks below, for what each does differently.
"""

import asyncio
from abc import ABC, abstractmethod
from time import time
from typing import FrozenSet, Optional
import traceback
from .params import BuildParameters, SchedulerParameters, build_params_store, default_operation_parameters
from scheduler.core.scp.scp import SCP
from scheduler.core.builder.modes import SchedulerModes, dispatch_with
from scheduler.core.components.collector.ignored_observations import ignored_observations
from scheduler.core.builder import Blueprints, GppBuilder
from scheduler.core.sources import Sources
from scheduler.services import logger_factory
from scheduler.services.telemetry import timed
from scheduler.services.plan_archive import PlanArchive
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
from scheduler.core.events.queue.scheduler_queue_client import EventHandlingError, SchedulerQueue
from scheduler.core.statscalculator import StatCalculator
from scheduler.graphql_mid.types import NewNightPlans, SNightTimelines, SRunSummary
from scheduler.graphql_mid.types import NightPlansError, ProposedNightPlans
from scheduler.core.events.queue.nightchanges import NightlyTimeline
from scheduler.night_monitor.event_sources import WeatherEventSource
from scheduler.services.visibility_aggregator import coordination
from lucupy.minimodel import NightIndex, ObservationID, VariantSnapshot, ImageQuality, CloudCover, Site, WaterVapor
from lucupy.timeutils import time2slots
from astropy.coordinates import Angle
from astropy import units as u


__all__ = ['EngineRT']

from ..core.components.ranker import DefaultRanker
from ..shared_queue import plan_response_subscribers, last_plan_responses

_logger = logger_factory.create_logger(__name__)


class EngineRT(ABC):
    """
    The engine core: the event loop (run), what every event goes through (handle_event) and
    how a plan is computed (_compute_event_plan), the same in every mode.

    A subclass says what its mode does differently, through these hooks:

    - _event_received: what an event changes before it is looked at.
    - _prepare_plan: what is done before each plan (operation rebuilds the pipeline).
    - _plan: around the optimizer run (a multi-night run charges the plan given up).
    - _proposes_plan / _propose: whether a plan waits for an operator to accept it.
    - _delivered_timeline: what of the timeline is sent (operation leaves out the earlier plans).
    - _plan_took_effect: after a plan takes effect (operation archives it).
    - _night_ended: at the end of the night, whether the loop waits for the next one.
    - _plan_failed: after a plan fails.
    """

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
    ):
        """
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
                at every build, as the operation process does.
        """
        _logger.debug(f"Initializing {type(self).__name__}...")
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
        self._own_build_params = build_params
        # The night of the pipeline this engine plans: the operation process always plans
        # tonight's, night 0; a multi-night run moves it on (MultiNightEngine.start_night).
        self.current_night = NightIndex(0)

    async def _build_params(self) -> BuildParameters:
        """The build parameters of the next plan: this engine's own, or the server's shared ones."""
        if self._own_build_params is not None:
            return self._own_build_params
        return await build_params_store.get()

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

        Every event inside a night of its site does, the evening twilight that starts it
        included. One before the night only changes what the night starts with (a weather
        change, say), and nothing is planned once the night is over (morning twilight, end of
        night).
        """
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
        Every event goes through here, in every mode: apply what it changes, record it, and
        compute a new plan if it triggers one.

        Returns:
            The new plans, or None when the event does not trigger a plan.
        """
        await self._event_received(event)
        triggers_plan = self.triggers_plan(event)
        self.event_history.record(event, triggers_plan)
        if not triggers_plan:
            _logger.info(f"Event '{event.description}' recorded; it does not trigger a new plan.")
            return None
        return await self.compute_event_plan(event)

    async def compute_event_plan(self, event: Event):
        """Compute a new plan for the given event, gated by the aggregator interlock."""
        return await self._run_gated(event, self._compute_event_plan)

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
                    end_timeslot = time2slots(time_slot_length, ongoing.busy_until - night_start)
                    if end_timeslot > event_timeslot:
                        _logger.info(
                            f"{site.name} is executing {ongoing.obs_id.id} until about {ongoing.expected_end}"
                            + (f", its group until about {ongoing.group_end}" if ongoing.group_end else "")
                            + "; the plan starts once it finishes."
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

    def _event_sites(self, event: Event) -> FrozenSet[Site]:
        """The sites an event plans: its own, or every site for an event with none."""
        if event.site is not None and event.site in self.params.sites:
            return frozenset({event.site})
        return frozenset(self.params.sites)

    def _inside_night(self, event: Event) -> bool:
        """Whether the event happens after the start and before the end of the night, at one of its sites."""
        collector = self.scp.collector
        return any(
            start < event.time < end
            for start, end in (
                collector.get_night_length(site, self.current_night) for site in self._event_sites(event)
            )
        )

    def _apply_event_conditions(self, event: Event) -> None:
        """What an event changes in the pipeline's state: a weather change, its site's conditions."""
        if self.scp is None:
            return
        if isinstance(event, WeatherChangeEvent) and event.site in self.params.sites:
            self.scp.selector.update_site_variant(event.site, event.variant_change)

    def _plan(
        self,
        start_timeslot,
        ongoing,
        night_idx: NightIndex,
        sites: FrozenSet[Site],
        group_kept: FrozenSet[ObservationID] = frozenset(),
    ):
        """
        Plan a night from ``start_timeslot``. Blocking: run it in a thread.

        Args:
            sites (FrozenSet[Site]): the sites that follow the new plan.
        """
        plans = self.scp.run_rt(start_timeslot, ongoing, night_idx=night_idx, group_kept=group_kept)
        self._drop_pseudo_time_accounting(plans)
        return plans

    async def _compute_event_plan(self, event: Event):
        """
        Compute a new plan based on the given event.

        Args:
            event (Event): The event to compute the plan for.
        Returns:
            NewNightPlans, or ProposedNightPlans if the plan waits for an operator's decision.
        """
        await self._prepare_plan(event)

        # Read on every plan, so a change in the UI takes effect without rebuilding the Collector.
        if self.params.mode is SchedulerModes.OPERATION:
            self.scp.collector.apply_ignored_observations(ignored_observations.get())

        sites = self._event_sites(event)
        night_idx = self.current_night
        start_timeslot = await self._compute_event_start_timeslot(event, night_idx)

        # Done as of their expected end, so the plan that starts then does not schedule them again.
        ongoing = {o.obs_id: o.busy_until for o in event.ongoing_observations.values()}
        # Only where the Night Monitor kept the rest of the group is all of it done: anywhere else
        # GreedyMax must still be able to plan what is left of it.
        group_kept = frozenset(o.obs_id for o in event.ongoing_observations.values() if o.group_end is not None)
        plans = await asyncio.to_thread(self._plan, start_timeslot, ongoing, night_idx, sites, group_kept)

        # The start timeslot section above already released the lock, so the Night Monitor
        # readers are only blocked while the timeline is actually being updated.
        async with self.nightly_timeline_store.mutate() as live_timeline:
            # A proposed plan is stitched onto a copy: the plan in effect, the one the Night
            # Monitor watches, changes when someone accepts it.
            propose = self._proposes_plan()
            nightly_timeline = self.nightly_timeline_store.copy_timeline() if propose else live_timeline
            # Only the event's sites follow the new plan; the others keep theirs.
            for site in sorted(sites, key=lambda s: s.name):
                nightly_timeline.add(night_idx, site, start_timeslot[site][night_idx], event, plans.plans[site])
                nightly_timeline.calculate_time_losses(night_idx, site)
            # So the Night Monitor can tell an edit to an observation the plan passed over from a new one.
            collected_ids = frozenset(self.scp.collector.get_observation_ids())
            if not propose:
                self.nightly_timeline_store.set_collected_observation_ids(collected_ids)
            delivered = self._delivered_timeline(nightly_timeline)
            run_summary = StatCalculator.calculate_stitched_timeline_stats(
                delivered, self.params.night_indices, self.params.sites, self.scp.collector, self.scp.ranker
            )
            s_timelines = SNightTimelines.from_computed_stitched_timelines(delivered, self.scp.collector.get_program)
        s_plan_summary = SRunSummary.from_computed_run_summary(run_summary)

        if propose:
            return self._propose(event, nightly_timeline, collected_ids, s_timelines, s_plan_summary)

        # Outside the mutate block on purpose: a listener reads the plan back, and the store's
        # lock is not reentrant.
        for site in self.params.sites:
            await self.nightly_timeline_store.plan_published(site)

        response = NewNightPlans(night_plans=s_timelines, plans_summary=s_plan_summary)
        self._plan_took_effect(event, response)
        return response

    async def _report_failure(self, error: Exception) -> None:
        """An event, or its plan, failed: every subscriber is told, and the loop goes on."""
        traceback.print_exception(error)
        _logger.error(f"Error in scheduler process: {error}")
        self._plan_failed()
        await self._broadcast(NightPlansError(error=str(error)))

    async def _broadcast(self, response) -> None:
        for q in plan_response_subscribers.get(self.process_id, set()):
            await q.put(response)

    # Hooks: what a mode does differently.

    @abstractmethod
    async def _event_received(self, event: Event) -> None:
        """What an event changes, before handle_event decides whether it plans."""

    @abstractmethod
    async def _prepare_plan(self, event: Event) -> None:
        """Get the pipeline ready for the event's plan."""

    @abstractmethod
    async def _night_ended(self, event: EndOfNightEvent) -> bool:
        """
        The end of the night was handled.

        Returns:
            Whether the loop goes on to the next night (True) or returns (False).
        """

    def _proposes_plan(self) -> bool:
        """Whether the plan being computed waits for an operator's decision. Never, by default."""
        return False

    def _delivered_timeline(self, timeline: NightlyTimeline) -> NightlyTimeline:
        """
        What is sent and archived of the timeline a plan was just added to. All of it, by default:
        each plan stitched after what the ones before it had scheduled up to its start.
        """
        return timeline

    def _propose(
        self,
        event: Event,
        timeline: NightlyTimeline,
        collected_ids: FrozenSet,
        s_timelines: SNightTimelines,
        s_plan_summary: SRunSummary,
    ) -> ProposedNightPlans:
        """Keep a plan for an operator's decision. Only for an engine whose _proposes_plan says so."""
        raise NotImplementedError(f'{type(self).__name__} does not propose plans.')

    def _plan_took_effect(self, event: Event, response: NewNightPlans) -> None:
        """A new plan is in effect and about to be sent."""

    def _plan_failed(self) -> None:
        """A plan failed: the error is sent to the subscribers next."""

    async def run(self):
        """
        Consume the events of the queue one at a time, in every mode: each goes through
        handle_event, and a plan it gets is sent to every subscriber of this process at once.
        At the end of the night it goes on to the next night or returns, as _night_ended says.
        An event whose handling fails is reported to the subscribers, and the loop goes on;
        an end of night that fails still ends the night, or the loop would wait for an event
        that never comes.
        """
        try:
            # Run the event loop while still in the same night
            while True:
                try:
                    # Wait for the next event
                    try:
                        event, plan = await self.scheduler_queue.consume_events(self.handle_event)
                    except EventHandlingError as e:
                        await self._report_failure(e)
                        event, plan = e.event, None
                    _logger.debug(f"Received scheduler event: {event}")

                    # Check if we have reached the end of the night
                    if isinstance(event, EndOfNightEvent):
                        if await self._night_ended(event):
                            _logger.info("Night end event received, waiting for the next night.")
                            continue
                        _logger.info("Night end event received, ending night scheduling loop.")
                        break
                    if plan is None:
                        continue
                    # Plan is already computed by the callback in consume_events.
                    # Kept before publishing, so a UI subscribing meanwhile gets it either way.
                    # A failed plan is not kept: the last good one is still the plan in effect.
                    # A proposal is kept for new subscribers by _propose.
                    if not isinstance(plan, ProposedNightPlans):
                        last_plan_responses[self.process_id] = plan
                    await self._broadcast(plan)

                except Exception as e:
                    await self._report_failure(e)

        except asyncio.CancelledError:
            _logger.info("Scheduler process was cancelled.")
            # Passed on, so whatever awaits the loop (a multi-night run) stops too.
            raise

        except Exception as e:
            _logger.error(f"Error in scheduler process: {e}")
            raise
