# Copyright (c) 2016-2025 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
import asyncio
import time
from datetime import timedelta
from functools import partial
from typing import ClassVar, Dict, Tuple, Callable, Awaitable, Optional

from scheduler.core.events.queue import (
    Event,
    NightlyTimelineStore,
    ObservationActivationEvent,
    OnDemandScheduleEvent,
    TimelineListener,
)
from scheduler.night_monitor.event_sources import ODBEventSource
from scheduler.night_monitor.execution_tracker import ExecutionTracker
from .event_handler import EventHandler
from .collected_changes import changes_from_collected
from .obscalc_visibility import (
    build_conditions,
    calculate_and_store_visibility,
    get_visibility_changes,
    refresh_visibility_if_changed,
    site_key_from_instrument,
    sight_visibility_enabled,
)
from gpp_client.generated.scheduler_observations_updates import (
    SchedulerObservationsUpdates,
    SchedulerObservationsUpdatesObscalcUpdate,
    SchedulerObservationsUpdatesObscalcUpdateValue,
)

from lucupy.minimodel import ALL_SITES, Site, Observation, ObservationID, ObservationStatus

from scheduler.services import logger_factory
from scheduler.services.visibility_aggregator.aggregator import is_night_in_progress
from ...core.events.queue.scheduler_queue_client import SchedulerQueue

_logger = logger_factory.create_logger(__name__)


class SchedulerIdleTimer:
    """
    A single pending wake-up. Arming replaces whatever was pending, so a timer never runs twice.
    """

    # Grace given to an observation on top of its estimated execution time.
    WAITING_OFFSET: ClassVar[timedelta] = timedelta(minutes=2)

    def __init__(self) -> None:
        self._task: asyncio.Task[None] | None = None

    @staticmethod
    async def _run(delay: float, callback: Callable[[], Awaitable[None]]) -> None:
        try:
            if delay > 0:
                await asyncio.sleep(delay)
            await callback()
        except asyncio.CancelledError:
            raise
        except Exception:
            _logger.exception("Timer callback failed")

    def set(self, delay: float, callback: Callable[[], Awaitable[None]], with_offset: bool = False) -> None:
        self.cancel()
        if with_offset:
            delay += SchedulerIdleTimer.WAITING_OFFSET.total_seconds()
        self._task = asyncio.create_task(self._run(delay, callback))

    def cancel(self) -> None:
        """Disarm. Safe to call when nothing is pending."""
        task, self._task = self._task, None
        # A callback that rearms timers runs inside this very task; cancelling it there would kill
        # the callback halfway through.
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()

    @property
    def pending(self) -> bool:
        return self._task is not None and not self._task.done()


class ODBEventHandler(EventHandler, TimelineListener):
    """
    Handles ODB events. To check the different subscriptions go to ODBEventSource.

    Also watches the plan in effect as a :class:`TimelineListener`, so a site that never reports
    anything to the ODB is still noticed as idle. Register it with the store to enable that.

    With an :class:`ExecutionTracker`, every plan it requests carries what each site is executing, so
    the plan waits for it to finish.
    """

    # How much the Scheduler can wait idle without anything set
    WAITING_THRESHOLD: ClassVar[timedelta] = timedelta(minutes=10)

    _DISPATCH_MAP: Dict[str, Tuple[callable, callable]]

    def __init__(
        self,
        scheduler_queue: SchedulerQueue,
        nightly_timeline_store: Optional[NightlyTimelineStore] = None,
        execution_tracker: Optional[ExecutionTracker] = None,
    ):
        super().__init__(scheduler_queue, nightly_timeline_store)
        self.execution_tracker = execution_tracker
        # Per site: the sites execute independently, so a GN observation running must not keep
        # GS from noticing that it has gone quiet.
        self.observation_execution_timer: Dict[Site, SchedulerIdleTimer] = {
            site: SchedulerIdleTimer() for site in ALL_SITES
        }
        self.idle_timer: Dict[Site, SchedulerIdleTimer] = {site: SchedulerIdleTimer() for site in ALL_SITES}

    @staticmethod
    def _sites_of(event: Event) -> Tuple[Site, ...]:
        """The sites an event applies to. Some are raised for every site at once (ALL_SITES)."""
        return tuple(event.site) if isinstance(event.site, (frozenset, set)) else (event.site,)

    def _is_executing(self, site: Site, obs_id: ObservationID) -> bool:
        """Whether the site is executing this observation right now, as the ExecutionTracker knows it."""
        if self.execution_tracker is None:
            return False
        ongoing = self.execution_tracker.ongoing((site,)).get(site)
        return ongoing is not None and ongoing.obs_id == obs_id

    @staticmethod
    def _is_interrupting_too(value: SchedulerObservationsUpdatesObscalcUpdateValue) -> bool:
        """An INTERRUPTING ToO stops what is executing; a RAPID one waits for it to finish."""
        too = value.scheduling_constraints.too_activation
        return str(getattr(too, 'value', too)) == 'INTERRUPTING'

    async def _request_new_plan(
        self, event: Event, unexecutable: Optional[ObservationID] = None, interrupt: bool = False
    ) -> None:
        """
        Ask the Engine for a new plan.

        Every trigger in this handler goes through here so the pending wait is always dropped
        first: once a new plan is requested, the observation we were waiting on is no longer the
        one the plan expects, and any idle countdown is measuring against a plan about to be
        replaced. The idle watch is then rearmed, so a site that goes quiet after this event
        still gets picked up.

        Args:
            unexecutable (Optional[ObservationID]): observation the event took out of execution
                (deleted, INACTIVE, DEFINED). It will not finish, so the plan does not wait for it.
            interrupt (bool): drop whatever the sites are executing and plan from now (an
                interrupting ToO). The plan does not wait for any of it.
        """
        sites = self._sites_of(event)
        for site in sites:
            self.observation_execution_timer[site].cancel()
            self.idle_timer[site].cancel()

        if self.execution_tracker is not None and not interrupt:
            ongoing = self.execution_tracker.ongoing(sites, exclude=unexecutable)
            if ongoing:
                # Set, if any, ongoing observations
                event = await self._with_ongoing(event, ongoing)

        await self.scheduler_queue.add_schedule_event(event)

        for site in sites:
            self._arm_idle_timer(site)

    def _arm_idle_timer(self, site: Site) -> None:
        """
        Watch a site that is not expected to be executing anything.

        If WAITING_THRESHOLD passes with no ODB activity, the plan in effect is stale enough to
        be worth recomputing (conditions and the clock have moved on), so request a new one.
        """
        self.observation_execution_timer[site].cancel()
        self.idle_timer[site].set(
            ODBEventHandler.WAITING_THRESHOLD.total_seconds(),
            partial(self._on_idle_timeout, site),
        )

    def _arm_execution_timer(self, site: Site, observation: Observation, duration: Optional[timedelta] = None) -> None:
        """
        The plan is being followed, so wait the observation out instead of replanning now.

        The timer runs for the estimated execution time plus WAITING_OFFSET. If the ODB has not
        reported the observation finished by then, we are behind schedule and replan.

        Args:
            duration (Optional[timedelta]): how long to wait instead of the whole sequence's
                execution time, for when the plan only gave the observation part of it.
        """
        self.idle_timer[site].cancel()
        estimate = duration if duration is not None else observation.exec_time()
        self.observation_execution_timer[site].set(
            estimate.total_seconds(),
            partial(self._on_execution_timeout, site, observation.id),
            with_offset=True,
        )

    async def on_plan_published(self, site: Site) -> None:
        """
        A plan just took effect for the site, so start counting from now.

        Without this the idle watch only ever begins after an ODB event, which means a night
        that starts and simply stays quiet is never noticed: nothing reports to the ODB, so
        nothing arms the timer. Re-arming on every plan also restarts the countdown from when
        the plan actually took effect rather than from when it was requested.
        """
        if self.observation_execution_timer[site].pending:
            # Something is running and we are already waiting it out. A new plan does not make
            # the site any less busy, and the execution watch is the one worth keeping.
            return
        _logger.info(f'Plan in effect for {site.name}. Watching for idle time.')
        self._arm_idle_timer(site)

    async def on_timeline_reset(self) -> None:
        """
        The night is over. Stand down, so nothing wakes up asking for a plan for a dead night.
        """
        for site in ALL_SITES:
            self.observation_execution_timer[site].cancel()
            self.idle_timer[site].cancel()

    async def _on_idle_timeout(self, site: Site) -> None:
        """No ODB activity for WAITING_THRESHOLD: recompute so the plan matches the current time."""
        # Idle loop stops here until the next plan published re-arms it (at the latest, GS evening twilight).
        if not await asyncio.to_thread(is_night_in_progress):
            _logger.info(f'{site.name} idle outside dark time; leaving the daytime to the visibility aggregator.')
            return
        _logger.info(f'{site.name} idle for {ODBEventHandler.WAITING_THRESHOLD}. Requesting a new plan.')
        await self._request_new_plan(
            OnDemandScheduleEvent(
                site=site,
                time=await self._reference_time(site),
                description=f'Scheduler idle at {site.name} for {ODBEventHandler.WAITING_THRESHOLD}. Recalculate...',
            )
        )

    async def _on_execution_timeout(self, site: Site, obs_id: ObservationID) -> None:
        """The observation we were waiting on overran its estimate: the plan is behind, replan."""
        _logger.info(f'Observation {obs_id.id} overran its estimated execution time. Requesting a new plan.')
        await self._request_new_plan(
            ObservationActivationEvent(
                site=site,
                observation_id=obs_id,
                time=await self._reference_time(site),
                description=f'Observation {obs_id.id} did not complete within its estimated execution time. '
                f'Recalculate...',
            )
        )

    def _build_dispatch_map(self) -> Dict[str, Tuple[Callable, Callable]]:
        return {
            ODBEventSource.OBSERVATION_EDIT: (
                self.parse_observation_edit_event,
                self._on_observation_edit,
            ),
        }

    async def _on_created_edit(self, event: SchedulerObservationsUpdatesObscalcUpdate):
        """
        A new observation was created. If it is READY, compute and store its
        visibility for the program's active window (so the realtime collector can
        see it before the next semester-wide aggregation run), then trigger a new
        plan request.

        Args:
            event (SchedulerObservationsUpdatesObscalcUpdate): The observation edit type created.
        """
        # If the observation is a ToO we trigger a new plan request
        if event.value.workflow.value.state == 'READY':
            _logger.warning(f'New observation {event.value.id} was created with already READY state.')
            await self._request_new_plan(
                ObservationActivationEvent(
                    site=ALL_SITES,
                    observation_id=event.value.id,
                    time=await self._reference_time(),
                    description=f'Observation {event.value.id} created from plan: {event.edit_type}',
                ),
                interrupt=self._is_interrupting_too(event.value),
            )

    async def _on_deleted_edit(self, event: SchedulerObservationsUpdatesObscalcUpdate):
        """
        An observation was deleted. Check if is in the current plan to retrieve a new plan.
        Otherwise, we keep the current plan.

        Args:
            event (MockObservationEdit): The observation edit type deleted.
        """
        # Visits stores ObservationIDs, no internal ids
        deleted_obs = event.value.reference.label

        # TODO: OR GROUP support. how do we know an observation belongs two too sites.
        # If is correctly added then it should appear in the other site

        for site in ALL_SITES:
            # Retrieve last plan observations IDs
            obs_ids = await self.nightly_timeline_store.planned_observation_ids(site)
            if ObservationID(deleted_obs) in obs_ids:
                await self._request_new_plan(
                    ObservationActivationEvent(
                        site=site,
                        observation_id=event.value.id,
                        time=await self._reference_time(site),
                        description=f'Observation {deleted_obs} deleted from plan',
                    ),
                    unexecutable=ObservationID(deleted_obs),
                )
                break  # to not trigger two events

    async def _on_updated_edit(self, event: SchedulerObservationsUpdatesObscalcUpdate):
        """
        An updated edit is most of the workflow in our current setup
        Check if the conditions in an observation was changed.

        Args:
            event (SchedulerObservationsUpdatesObscalcUpdate): The observation edit type updated.
        """
        instrument = event.value.instrument if event.value.instrument else None
        if instrument is None:
            _logger.warning("Observation without instruments can't be selected!")
            return
        site_key = site_key_from_instrument(instrument)
        site = Site.GN if site_key in 'GN' else Site.GS

        # When the event happened, as far as the plan is concerned.
        when = await self._reference_time(site)

        updated_obs = event.value
        label = updated_obs.reference.label  # lucupy.ObservationID

        last_plan = await self.nightly_timeline_store.last_plan(site)
        if last_plan is None:
            # Nothing has been scheduled for this site yet, so there is no plan to compare against
            # and no timer worth arming.
            _logger.info(f'No plan in effect for {site.name}; skipping update for {label}.')
            return

        last_obs = last_plan.find(ObservationID(label))
        is_in_the_plan = last_obs is not None

        # The observation the plan wants to be running right now, which is not necessarily the one
        # the ODB just told us about.
        expected_obs = None
        expected_visit = None
        for visit in last_plan.visits:
            visit_end = visit.start_time + visit.time_slots * last_plan.time_slot_length
            if visit.start_time <= when < visit_end:
                expected_obs = visit.observation
                expected_visit = visit
                break

        if updated_obs.workflow.value.state == 'ONGOING':
            if is_in_the_plan:
                # It was part of the plan
                if expected_obs is None or expected_obs.id.id != label:
                    # We are not following the order of the plan
                    expecting = expected_obs.id.id if expected_obs else 'nothing'
                    await self._request_new_plan(
                        ObservationActivationEvent(
                            site=site,
                            observation_id=updated_obs.id,
                            time=when,
                            description=f'Plan was expecting {expecting} but got {label}. Recalculate...',
                        )
                    )
                elif self._is_executing(site, ObservationID(label)) and (
                    # The status always differs (the plan read it READY), so it is not an edit.
                    found := [c for c in changes_from_collected(last_obs, updated_obs) if not c.startswith('status ')]
                ):
                    # The observation being executed was edited (constraints, visibility...): what
                    # the plan placed is no longer what runs, so interrupt it and plan from now.
                    await self._request_new_plan(
                        ObservationActivationEvent(
                            site=site,
                            observation_id=updated_obs.id,
                            time=when,
                            description=f'Observation {label} was modified while executing: '
                            f'{"; ".join(found)}. Interrupting it.',
                        ),
                        unexecutable=ObservationID(label),
                    )
                else:
                    if last_obs.status is ObservationStatus.READY:
                        # READY -> ONGOING
                        # The plan is being followed, so do not trigger a new plan. Wait out the observation
                        # instead: if it has not completed by the time it should have, the timer
                        # fires and we plan then. The visit, not the whole sequence: the plan may only
                        # have given it part of it (a partial observation).
                        self._arm_execution_timer(
                            site, last_obs, expected_visit.time_slots * last_plan.time_slot_length
                        )

                    # ONGOING -> ONGOING
                    # Resuming a partial observation. This might be not true as the ODB Subscription
                    # only shows transitions
                    elif last_obs.status is ObservationStatus.ONGOING:
                        self._arm_execution_timer(
                            site, last_obs, expected_visit.time_slots * last_plan.time_slot_length
                        )

            else:
                if expected_obs:
                    msg = f'Expected observation {expected_obs.id.id} in the plan'
                else:
                    msg = 'The plan was not expecting any execution at this time.'

                await self._request_new_plan(
                    ObservationActivationEvent(
                        site=site,
                        observation_id=updated_obs.id,
                        time=await self._reference_time(site),
                        description=f'Observation {label} is currently being executed. {msg}',
                    )
                )
        if updated_obs.workflow.value.state == 'READY':
            if is_in_the_plan:
                # READY -> READY: the observation was edited while still pending.
                if last_obs.status is ObservationStatus.READY:
                    # What changed since the Collector read it: the plan's visits keep the Collector's
                    # observation, not GreedyMax's charged copy. The plan is requested either way:
                    # the obscalc update also fires on edits the event does not carry (sequence,
                    # execution digest), so this describes the change rather than gating it.
                    found = changes_from_collected(last_obs, updated_obs)

                    try:
                        # Transform from GPP to OCS
                        required = build_conditions(updated_obs)
                    except (AttributeError, KeyError, TypeError, ValueError) as exc:
                        _logger.warning(f'Could not read the constraints of {label}: {exc}')
                        required = None

                    if required is not None:
                        # The sky the plan was built against. Tighter constraints than that mean the
                        # observation no longer belongs where the plan put it.
                        sky = last_plan.conditions
                        if sky is not None and not (sky.cc <= required.cc and sky.iq <= required.iq):
                            found.append(
                                f'no longer fits the conditions the plan assumed (cc={sky.cc.name}, iq={sky.iq.name})'
                            )

                    if sight_visibility_enabled():
                        # With the local strategy nothing is stored ahead of time, so there is
                        # nothing to invalidate: the Collector computes visibility as it queries.
                        # The refresh runs before the plan is requested, so the Engine reads the
                        # recomputed rows instead of the ones just invalidated.
                        try:
                            changes = await get_visibility_changes()
                            refreshed = await refresh_visibility_if_changed(
                                updated_obs, observation_id=str(label), site_key=site_key, changes=changes
                            )
                            if refreshed is not None:
                                found.append(f'visibility recomputed for {refreshed.get("stored", 0)} night(s)')
                        except Exception as exc:
                            # An ODB or Sight blip must not stop the plan request.
                            _logger.warning(f'Could not refresh the visibility of {label}: {exc}')

                    changed = '; '.join(found) if found else 'other change detected'

                    # Still READY in the ODB while it slews, so it can already be executing. Then it
                    # is interrupted; any other observation in the plan leaves the ongoing one alone.
                    executing = self._is_executing(site, ObservationID(label))
                    await self._request_new_plan(
                        ObservationActivationEvent(
                            site=site,
                            observation_id=updated_obs.id,
                            time=await self._reference_time(site),
                            description=f'Observation {label} was modified: {changed}.'
                            + (' Interrupting it.' if executing else ''),
                        ),
                        unexecutable=ObservationID(label) if executing else None,
                    )
            else:
                # In the Collector but not the plan is an edit to an observation the Engine passed
                # over; only one the Collector did not have is new to the ODB.
                if ObservationID(label) in await self.nightly_timeline_store.collected_observation_ids():
                    description = f'Observation {label} was modified (collected, not in the plan).'
                    # TODO: Current collected observations are not stored and not handled so check for older state
                    # found = changes_from_collected(last_obs, updated_obs)
                    # if found:

                    # Update sight data because the change might have affected an observation.
                    if sight_visibility_enabled():
                        # Before the plan request, so the Engine reads the recomputed rows.
                        try:
                            changes = await get_visibility_changes()
                            await refresh_visibility_if_changed(
                                updated_obs, observation_id=str(label), site_key=site_key, changes=changes
                            )
                        except Exception as exc:
                            # An ODB or Sight blip must not stop the plan request.
                            _logger.warning(f'Could not refresh the visibility of {label}: {exc}')

                    await self._request_new_plan(
                        ObservationActivationEvent(
                            site=site,
                            observation_id=event.value.id,
                            time=await self._reference_time(site),
                            description=description,
                        )
                    )

                else:
                    description = f'New observation in the ODB: {label}'
                    # We do visibility and trigger a new plan
                    if sight_visibility_enabled():
                        # Gated visibility calculation, if strategy set to ``local`` this process is skipped
                        # entirely as the local calculation would be stored when the query is done in the Collector side.

                        t0 = time.perf_counter()
                        label = updated_obs.reference.label
                        if site_key is None or label is None:
                            _logger.warning(
                                f'Skipping visibility for observation {label}: could not resolve '
                                f'site/label (instrument={instrument}, label={label}).'
                            )
                        else:
                            _logger.info(
                                f'Resolved observation {label} -> {label} ({site_key}, {instrument}) '
                                f'in {time.perf_counter() - t0:.2f}s.'
                            )
                            await calculate_and_store_visibility(updated_obs, observation_id=label, site_key=site_key)

                    await self._request_new_plan(
                        ObservationActivationEvent(
                            site=site,
                            observation_id=event.value.id,
                            time=await self._reference_time(site),
                            description=description,
                        ),
                        interrupt=self._is_interrupting_too(updated_obs),
                    )

        if updated_obs.workflow.value.state == 'COMPLETED':
            if is_in_the_plan:
                # The observation we were waiting on finished on time, so drop the execution wait.
                # Nothing is executing now: if the next observation does not start within
                # WAITING_THRESHOLD, the idle timer replans.
                _logger.info(f'Observation {label} completed as planned. Watching {site.name} for idle time.')
                self._arm_idle_timer(site)

        if updated_obs.workflow.value.state in ('INACTIVE', 'DEFINED'):
            if is_in_the_plan:
                # Deactivated, or pulled back out of READY (e.g. READY -> DEFINED). It can no longer
                # be executed, so the plan is sending the telescope to an observation that will not run.
                state = updated_obs.workflow.value.state
                await self._request_new_plan(
                    ObservationActivationEvent(
                        site=site,
                        observation_id=updated_obs.id,
                        time=when,
                        description=f'Observation {label} is no longer executable ({state}) '
                        f'and was removed from the plan. Recalculate...',
                    ),
                    unexecutable=ObservationID(label),
                )

    async def _on_observation_edit(self, event: SchedulerObservationsUpdatesObscalcUpdate):
        """
        Handles all modifications (edits) to existing observations.

        Args:
            event (SchedulerObservationsUpdatesObscalcUpdate): The observation edit type.
            scheduler_queue (SchedulerQueue): Use to send new schedule request to the Engine.
        """
        # Check type of event

        _logger.info(
            f'Received ObservationEditEvent:'
            f' For observation {event.value.id} -> {event.edit_type}'
            f' Old calculation: {event.old_calculation_state} New calculation: {event.new_calculation_state}'
        )

        match event.edit_type:
            case 'CREATED':
                await self._on_created_edit(event)
            case 'UPDATED':
                await self._on_updated_edit(event)
            case 'HARD_DELETE':
                await self._on_deleted_edit(event)
            case _:
                raise NotImplementedError(f'Missing logic for this type of edit {event.edit_type}')

    @staticmethod
    def parse_observation_edit_event(
        raw_event: SchedulerObservationsUpdates,
    ) -> SchedulerObservationsUpdatesObscalcUpdate:
        return raw_event.obscalc_update
