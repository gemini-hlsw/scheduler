# Copyright (c) 2016-2024 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
import asyncio
from contextlib import aclosing
from typing import AsyncGenerator, Dict, List, Optional
from datetime import date, datetime, UTC
from uuid import uuid4
from zoneinfo import ZoneInfo

import numpy as np
import strawberry  # noqa
from strawberry.scalars import JSON
from astropy.time import Time
import astropy.units as u
from astropy.coordinates import Angle
from lucupy.minimodel import (
    ALL_SITES,
    CloudCover,
    ImageQuality,
    Site,
    TimeslotIndex,
    NightIndex,
    VariantSnapshot,
    WaterVapor,
)
from pydantic import ValidationError

from scheduler.context import schedule_id_var
from scheduler.core.builder import modes
from scheduler.core.builder.modes import SchedulerModes
from scheduler.core.components.ranker import RankerParameters
from scheduler.engine import Engine, SchedulerParameters
from scheduler.engine.simulation_run import run_simulation_plan
from scheduler.services.environment import (
    FileBasedEnvService,
    WeatherChange,
    align_to_first_night,
    assign_weather_changes,
    run_night_windows,
)
from scheduler.orchestration import process_manager
from scheduler.services.logger_factory import create_logger
from scheduler.shared_queue import (
    plan_response_subscribers,
    last_plan_responses,
    pending_plan_responses,
    build_parameters_subscribers,
    program_selection_subscribers,
    ignored_observations_subscribers,
)
from scheduler.core.components.collector.ignored_observations import ignored_observations
from scheduler.clients.gpp import gpp
from scheduler.services.sight.database.connection import session_scope
from scheduler.services.visibility_status.coverage import (
    get_coverage_summary,
    list_observation_coverage,
)
from scheduler.services.visibility_status.status import (
    get_aggregator_status as get_typed_aggregator_status,
)
from scheduler.services.visibility_status.tonight import list_visible_observations
from scheduler.services import plan_history
from scheduler.version import get_app_version

from .types import (
    SPlans,
    SNightTimelines,
    NewNightPlans,
    NightPlansError,
    Version,
    SRunSummary,
    NewPlansRT,
    NightPlansResponse,
    NightPlansResponseRT,
    NightTimesResponse,
    SiteNight,
    BuildParametersInput,
    BuildParametersResponse,
    AvailableProgram,
    ProgramSelection,
    IgnoredObservations,
    IgnorableObservation,
    VisibilityAggregatorStatus,
    VisibilityCoverage,
    ObservationCoveragePage,
    ObservationStatus,
    VisibleObservationsPage,
    SchedulerEvent,
    PlanStatusResponse,
    PlanDecision,
    GeneratedPlanNight,
    GeneratedPlanSummary,
    SimWeatherChange,
)
from .inputs import CreateNewScheduleInput, SimWeatherChangeInput

from ..core.plans import NightStats
from ..engine.params import build_params_store, default_night
from scheduler.core.events.queue import OnDemandScheduleEvent

_logger = create_logger(__name__)


def _requester(info: strawberry.Info) -> str:
    """Who sent the request: the SSO user the GraphQL server verified, or
    "anonymous" when auth is off (local runs) or the schema runs in-process."""
    context = info.context
    user = context.get("user") if isinstance(context, dict) else None
    return str(user) if user is not None else "anonymous"


def _requested_by(info: strawberry.Info) -> str:
    """The " by <name>" suffix for event descriptions; empty when anonymous."""
    context = info.context
    user = context.get("user") if isinstance(context, dict) else None
    return f" by {user.name}" if user is not None else ""


# TODO: All times need to be in UTC. This is done here but converted from the Optimizer plans, where it should be done.


def sync_schedule(params: SchedulerParameters) -> NewNightPlans:
    engine = Engine(params)
    plan_summary, timelines = engine.schedule()
    s_timelines = SNightTimelines.from_computed_stitched_timelines(timelines)
    s_plan_summary = SRunSummary.from_computed_run_summary(plan_summary)
    return NewNightPlans(night_plans=s_timelines, plans_summary=s_plan_summary)


def sync_rt_schedule(
    params: SchedulerParameters, night_start_time: Time, night_end_time: Time, initial_variant: VariantSnapshot
) -> NewPlansRT:
    engine = Engine(params, night_start_time=night_start_time, night_end_time=night_end_time)
    scp = engine.build()

    site = list(params.sites)[0]

    scp.selector.update_site_variant(site, initial_variant)
    plans = scp.run(site, np.array([NightIndex(0)]), TimeslotIndex(0))

    plans.plans[site].night_stats = NightStats({}, 0.0, 0, {}, {})
    plans.plans[site].alt_degs = []
    # Calculate altitude data
    for visit in plans.plans[site].visits:
        ti = scp.collector.get_target_info(visit.observation.id)
        end_time_slot = visit.start_time_slot + visit.time_slots
        values = ti[plans.night_idx].alt[visit.start_time_slot : end_time_slot]
        alt_degs = [val.dms[0] + (val.dms[1] / 60) + (val.dms[2] / 3600) for val in values]
        plans.plans[site].alt_degs.append(alt_degs)
    splans = SPlans.from_computed_plans(plans, params.sites, scp.collector.get_program)

    return NewPlansRT(night_plans=splans)


active_subscriptions: Dict[str, asyncio.Queue] = {}


def _check_run_mode(mode: SchedulerModes) -> None:
    """A server only runs plans of the mode it was started in (SCHEDULER_MODE).

    An OPERATION server runs none: its plans come from the operation process."""
    server_mode = modes.app_mode
    if server_mode is SchedulerModes.OPERATION:
        raise ValueError(
            'This server runs in OPERATION mode: its plans come from the operation process, not from runSchedule.'
        )
    if mode is not server_mode:
        raise ValueError(f'This server runs in {server_mode.name} mode and only accepts {server_mode.name} runs.')


def _check_operation_request(request: str) -> None:
    """Operation requests (the operation process, its plans and its shared build parameters)
    are only served by a server started in OPERATION mode (SCHEDULER_MODE=REALTIME), so, for
    example, a SIMULATION server never runs or changes an operation plan."""
    server_mode = modes.app_mode
    if server_mode is not SchedulerModes.OPERATION:
        raise ValueError(
            f'This server runs in {server_mode.name} mode and only accepts {server_mode.name} requests: '
            f'{request} is an OPERATION request.'
        )


def _weather_changes(changes: Optional[List[SimWeatherChangeInput]]) -> List[WeatherChange]:
    """The weather changes of a run request, as the engine takes them."""
    result = []
    for c in changes or []:
        time = c.time if c.time.tzinfo is not None else c.time.replace(tzinfo=UTC)
        variant = VariantSnapshot(
            iq=ImageQuality(c.iq),
            cc=CloudCover(c.cc),
            wv=WaterVapor(1.0 if c.wv is None else c.wv),
            wind_dir=Angle(c.wind_direction, unit=u.deg),
            wind_spd=c.wind_speed * (u.m / u.s),
        )
        result.append(WeatherChange(site=Site[c.site.name], time=time, variant=variant))
    return result


def _scheduler_params(new_schedule_input: CreateNewScheduleInput) -> SchedulerParameters:
    """The SchedulerParameters of a run requested through runSchedule."""
    start = datetime.fromisoformat(new_schedule_input.start_time).replace(tzinfo=ZoneInfo("UTC"))
    end = datetime.fromisoformat(new_schedule_input.end_time).replace(tzinfo=ZoneInfo("UTC"))

    ranker_params = RankerParameters(
        new_schedule_input.thesis_factor,
        new_schedule_input.power,
        new_schedule_input.met_power,
        new_schedule_input.vis_power,
        new_schedule_input.wha_power,
        new_schedule_input.air_power,
    )
    programs_list = new_schedule_input.programs or None
    _check_run_mode(new_schedule_input.mode)
    if new_schedule_input.mode is SchedulerModes.SIMULATION:
        # Each night of a simulation run is planned as the operation process plans one: both sites.
        nights = new_schedule_input.num_nights_to_schedule
        if nights is not None and nights < 1:
            raise ValueError('A simulation run plans at least one night.')
        range_nights = (end.date() - start.date()).days
        if nights is not None and nights > range_nights:
            raise ValueError(
                f'A simulation run of {nights} nights needs a visibility range of at least {nights} days; '
                f'this one has {range_nights}.'
            )
        if new_schedule_input.sites != ALL_SITES:
            raise ValueError('A simulation run plans both sites, as the operation process does.')
    elif new_schedule_input.weather_changes:
        raise ValueError('Only a simulation run takes weather changes.')

    return SchedulerParameters(
        start,
        end,
        new_schedule_input.sites,
        new_schedule_input.mode,
        ranker_params,
        new_schedule_input.semester_visibility,
        # Left out, the nights would be the whole visibility range; a simulation then plans one.
        (new_schedule_input.num_nights_to_schedule or 1)
        if new_schedule_input.mode is SchedulerModes.SIMULATION
        else new_schedule_input.num_nights_to_schedule,
        programs_list,
        ranker=new_schedule_input.ranker,
    )


@strawberry.type
class Query:
    @strawberry.field
    def version(self) -> Version:
        return Version(version=get_app_version(), changelog=[])

    @strawberry.field
    async def schedule_v2(self, info: strawberry.Info) -> str:
        _check_operation_request('scheduleV2')
        op_process = process_manager.get_operation_process()
        if op_process is None:
            raise ValueError("No operation process is running: schedule_v2 is only available in OPERATION mode.")

        # Schedule event with None time to compute the plan from start of the night
        await op_process.scheduler_queue.add_schedule_event(
            OnDemandScheduleEvent(
                site=None,
                description=f"Plan requested from the UI{_requested_by(info)} (start of night)",
                time=None,
                requested_by_user=True,
            )
        )
        return 'Plan is on the queue in the Operation Process!'

    @strawberry.field
    async def on_demand_schedule(self, info: strawberry.Info) -> str:
        _check_operation_request('onDemandSchedule')
        op_process = process_manager.get_operation_process()
        if op_process is None:
            raise ValueError("No operation process is running: on_demand_schedule is only available in OPERATION mode.")

        # Compute plan starting from the current time
        await op_process.scheduler_queue.add_schedule_event(
            OnDemandScheduleEvent(
                site=None,
                description=f"Plan requested from the UI{_requested_by(info)}",
                time=datetime.now(UTC),
                requested_by_user=True,
            )
        )
        return 'Plan is on the queue in the Operation Process!'

    @strawberry.field
    async def simulation_weather_changes(
        self,
        start_time: str,
        num_nights: int,
        gn_csv: Optional[str] = None,
        gs_csv: Optional[str] = None,
        align_to_run: bool = False,
        changes: Optional[List[SimWeatherChangeInput]] = None,
    ) -> List[SimWeatherChange]:
        """
        The weather changes a simulation run starting at ``startTime`` for ``numNights`` nights
        would get, and what it would do with each: set the conditions a night starts with, plan
        a site again during a night, or ignore it. For checking them before sending them with
        runSchedule. The weather always comes from the request: the server's own files are not
        read.

        Args:
            gn_csv, gs_csv: weather CSVs (validation's format) the user picked, as text.
            align_to_run: move the CSVs' changes by whole days, so their first night is the
                run's first night.
            changes: the changes themselves, e.g. a table edited in the UI, as runSchedule takes
                them. Given, the CSVs are not read and the changes are not aligned.
        """
        if num_nights < 1:
            raise ValueError('A simulation run plans at least one night.')
        start = datetime.fromisoformat(start_time).replace(tzinfo=ZoneInfo("UTC"))
        if changes is not None:
            weather = _weather_changes(changes)
            align_to_run = False
        else:
            csvs = {Site.GN: gn_csv, Site.GS: gs_csv}
            weather = [
                c for site, text in csvs.items() if text for c in FileBasedEnvService.read_weather_csv(text, site)
            ]
        windows = await asyncio.to_thread(run_night_windows, start, range(num_nights), ALL_SITES)
        if align_to_run:
            weather = align_to_first_night(weather, windows)
        return [SimWeatherChange.from_assigned(a) for a in assign_weather_changes(weather, windows)]

    @strawberry.field
    async def plan_status(self) -> PlanStatusResponse:
        """Whether the operation Scheduler is computing a plan right now, whoever triggered it."""
        _check_operation_request('planStatus')
        op_process = process_manager.get_operation_process()
        if op_process is None:
            raise ValueError("No operation process is running: plan_status is only available in OPERATION mode.")
        return PlanStatusResponse.from_plan_status(op_process.plan_status.current)

    @strawberry.field
    async def operation_night(self) -> list[SiteNight]:
        """The default night the operation process plans for, per site: tonight's
        12-degree twilights, or the next night's once tonight is over.

        Custom night times in the build parameters do not change it, and it is known
        before any plan is computed. Empty on servers not running in OPERATION mode.
        """
        if modes.app_mode is not SchedulerModes.OPERATION:
            return []
        op_process = process_manager.get_operation_process()
        if op_process is None:
            return []
        now = datetime.now(UTC)
        nights = []
        for site in sorted(op_process.params.sites, key=lambda s: s.name):
            start, end = await asyncio.to_thread(default_night, site, now)
            nights.append(SiteNight(site=site, start=start, end=end))
        return nights

    @strawberry.field
    async def available_programs(self, night_date: Optional[date] = None) -> list[AvailableProgram]:
        """Programs active on a given night.

        ``nightDate`` defaults to the night the stored build parameters target,
        so an older build shows the programs of that night and not of today.
        """
        if night_date is None:
            build_params = await build_params_store.get()
            night_date = build_params.program_date()

        results = await gpp.client.scheduler.get_all_reference_labels(
            date=night_date.isoformat() if night_date is not None else None
        )

        return [AvailableProgram(id=p[1], ref_label=p[0]) for p in results]

    @strawberry.field
    async def ignorable_observations(self) -> list[IgnorableObservation]:
        """The observations the operation Scheduler loaded, to search for one to ignore.
        Empty until its first build."""
        _check_operation_request('ignorableObservations')
        op_process = process_manager.get_operation_process()
        scp = getattr(op_process.engine, 'scp', None) if op_process is not None and op_process.engine else None
        if scp is None:
            return []
        collector = scp.collector
        return [
            IgnorableObservation(id=obs.id.id, program_id=program_id.id, title=obs.title)
            for program_id in list(collector.get_program_ids())
            for obs in collector.get_program(program_id).observations()
        ]

    @strawberry.field
    async def visibility_aggregator_status(self) -> VisibilityAggregatorStatus:
        """Is the aggregator running, and when will it finish?

        Reads Postgres only, so this is the one Visibility field cheap enough
        to poll.
        """
        status = await get_typed_aggregator_status()
        return VisibilityAggregatorStatus.from_service(status)

    @strawberry.field
    async def visibility_coverage(self, night_date: Optional[date] = None, refresh: bool = False) -> VisibilityCoverage:
        """Does the Sight DB hold visibility for everything the ODB expects?
        Reads the ODB at most every few minutes; ``refresh`` reads it now.
        ``nightDate`` defaults to the current night.

        """
        summary = await get_coverage_summary(night_date, refresh=refresh)
        return VisibilityCoverage.from_service(summary)

    @strawberry.field
    async def observation_coverage(
        self,
        night_date: Optional[date] = None,
        status: Optional[ObservationStatus] = None,
        site: Optional[str] = None,
        program_label: Optional[str] = None,
        search: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
        refresh: bool = False,
    ) -> ObservationCoveragePage:
        """Which observations are missing or being updated, one page at a time.
        ``refresh`` reads the ODB now instead of serving the last read."""
        page = await list_observation_coverage(
            night_date=night_date,
            status=status.value if status is not None else None,
            site=site,
            program_label=program_label,
            search=search,
            limit=limit,
            offset=offset,
            refresh=refresh,
        )
        return ObservationCoveragePage.from_service(page)

    @strawberry.field
    async def visible_observations(
        self,
        site: str,
        night_date: Optional[date] = None,
        limit: int = 50,
        offset: int = 0,
        min_remaining_minutes: int = 1,
    ) -> VisibleObservationsPage:
        """What is visible at a site tonight, and for how long.

        ``nightDate`` defaults to that site's current night — GN and GS roll
        over at different instants, so each resolves its own.
        """
        async with session_scope() as session:
            page = await list_visible_observations(
                session,
                site=site,
                night_date=night_date,
                limit=limit,
                offset=offset,
                min_remaining_minutes=min_remaining_minutes,
            )
        return VisibleObservationsPage.from_service(page)

    @strawberry.field
    async def generated_plan_nights(self, limit: int = 60, mode: Optional[str] = None) -> list[GeneratedPlanNight]:
        """The most recent nights with stored plans, newest first. ``mode`` keeps only the plans of
        servers in that scheduler mode (operation, simulation)."""
        async with session_scope() as session:
            nights = await plan_history.list_plan_nights(session, limit=min(limit, 366), mode=mode)
        return [GeneratedPlanNight(night_date=n.night_date, plan_count=n.plan_count) for n in nights]

    @strawberry.field
    async def generated_plans(self, night_date: date, mode: Optional[str] = None) -> list[GeneratedPlanSummary]:
        """Every plan stored for a night, oldest first, without its content."""
        async with session_scope() as session:
            rows = await plan_history.list_night_plans(session, night_date, mode=mode)
        return [GeneratedPlanSummary.from_row(row) for row in rows]

    @strawberry.field
    async def generated_plan_content(self, plan_id: int) -> Optional[JSON]:
        """A stored plan as the UI received it: ``{nightPlans, plansSummary}``. Null if there is none."""
        async with session_scope() as session:
            return await plan_history.get_plan_content(session, plan_id)

    @strawberry.field
    async def build_parameters(self) -> BuildParametersResponse:
        _check_operation_request('buildParameters')
        build_params = await build_params_store.get()

        return BuildParametersResponse(
            night_times=[
                NightTimesResponse(
                    site=k.value[0],
                    start=v.night_start if v.night_start else None,
                    end=v.night_end if v.night_end else None,
                )
                for k, v in build_params.night_times.items()
            ]
            if build_params.night_times
            else None,
            visibility_start=build_params.visibility_start,
            visibility_end=build_params.visibility_end,
            visibility_nights=build_params.visibility_nights,
            program_list=build_params.program_list,
            simulated_now=build_params.simulated_now,
        )


@strawberry.type
class Subscription:
    @strawberry.subscription
    async def run_schedule(
        self, info: strawberry.Info, new_schedule_input: CreateNewScheduleInput
    ) -> AsyncGenerator[NightPlansResponse, None]:
        """
        Run a schedule and send its plans, or a NightPlansError, to this subscription alone.
        Each run builds its own pipeline in the server's mode, so it needs no scheduler process
        and never shares state with other users' runs. VALIDATION runs the batch Engine on OCS
        data and sends one result; SIMULATION simulates its nights with the operation engine
        (EngineRT) on GPP data with the SIM services, and sends every plan as it is computed,
        then all the nights' plans. A run of any other mode is refused. The run belongs to the
        connection that asked for it, so concurrent users never get each other's
        plans and no id has to be agreed on beforehand. Ending the subscription
        stops waiting for the run; the computation itself cannot be interrupted
        and finishes in its thread.
        """
        # Names the run in the logs and telemetry; copied into the run's thread.
        run_id = uuid4().hex[:12]
        schedule_id_var.set(run_id)
        try:
            params = _scheduler_params(new_schedule_input)
        except Exception as e:
            _logger.warning(f"Rejected schedule run {run_id}: {e}")
            yield NightPlansError(error=str(e))
            return

        _logger.info(f"Scheduling run {run_id} started (requested by {_requester(info)})\n{params}")
        try:
            if params.mode is SchedulerModes.SIMULATION:
                # The operation engine, private to this run, sends every plan as it computes it.
                # It runs on the loop: its CPU-bound steps already go to threads, and the GPP
                # client is per loop.
                # Closed with the subscription, which stops the run.
                async with aclosing(
                    run_simulation_plan(
                        params,
                        run_id,
                        _requested_by(info),
                        weather_changes=_weather_changes(new_schedule_input.weather_changes),
                    )
                ) as run_plans:
                    async for plans in run_plans:
                        yield plans
                return
            result = await asyncio.to_thread(sync_schedule, params)
        except asyncio.CancelledError:
            _logger.info(f"Schedule run {run_id} abandoned: its subscriber left.")
            raise
        except Exception as e:
            _logger.exception(f"Schedule run {run_id} failed.")
            result = NightPlansError(error=str(e))
        yield result

    @strawberry.subscription
    async def queue_schedule(self, schedule_id: str) -> AsyncGenerator[NightPlansResponseRT, None]:
        _check_operation_request('queueSchedule')
        if schedule_id not in plan_response_subscribers:
            plan_response_subscribers[schedule_id] = set()

        client_queue = asyncio.Queue()
        plan_response_subscribers[schedule_id].add(client_queue)

        try:
            # Subscribed first, so a plan published in between is not lost. At worst
            # it arrives twice, which is harmless: the UI replaces the whole plan.
            # Both read before the first yield, so they belong to the same moment: the
            # plan in effect, then the proposal still waiting for a decision, if any.
            last_plan = last_plan_responses.get(schedule_id)
            pending_plan = pending_plan_responses.get(schedule_id)
            if last_plan is not None:
                _logger.info(f"Subscription: Replaying last plan for {schedule_id}")
                yield last_plan
            if pending_plan is not None:
                _logger.info(f"Subscription: Replaying the proposed plan for {schedule_id}")
                yield pending_plan
            while True:
                try:
                    _logger.info(f"Subscription: Waiting for plan response for {schedule_id}")
                    result = await client_queue.get()  # Wait for item from the queue
                    _logger.info(f"Subscription: Received plan response for {schedule_id}")
                    _logger.debug(f'Result: {result}')
                    yield result  # Yield item to the subscription
                except Exception as e:
                    _logger.error(f'Error: {e}')
                    yield NightPlansError(error=f'Error: {e}')
                    raise
        finally:
            plan_response_subscribers[schedule_id].discard(client_queue)
            if not plan_response_subscribers[schedule_id]:
                del plan_response_subscribers[schedule_id]

    @strawberry.subscription
    async def build_parameters_updates(self) -> AsyncGenerator[BuildParametersResponse, None]:
        _check_operation_request('buildParametersUpdates')
        client_queue = asyncio.Queue()
        build_parameters_subscribers.add(client_queue)

        try:
            while True:
                try:
                    _logger.info("Subscription: Waiting for build parameters update")
                    result = await client_queue.get()  # Wait for item from the queue
                    _logger.info("Subscription: Received build parameters update")
                    _logger.debug(f'Result: {result}')
                    yield BuildParametersResponse(
                        night_times=[
                            NightTimesResponse(
                                site=k.value[0],
                                start=v.night_start if v.night_start else None,
                                end=v.night_end if v.night_end else None,
                            )
                            for k, v in result.night_times.items()
                        ]
                        if result.night_times
                        else None,
                        visibility_start=result.visibility_start,
                        visibility_end=result.visibility_end,
                        visibility_nights=result.visibility_nights,
                        program_list=result.program_list,
                        simulated_now=result.simulated_now,
                    )  # Yield item to the subscription
                except Exception as e:
                    _logger.error(f'Error: {e}')
                    yield BuildParametersResponse(
                        night_times=[], visibility_start=None, visibility_end=None, program_list=[]
                    )
                    raise
        finally:
            build_parameters_subscribers.discard(client_queue)

    @strawberry.subscription
    async def program_selection_updates(self) -> AsyncGenerator[ProgramSelection, None]:
        """The shared program selection: the current one first, then every change."""
        _check_operation_request('programSelectionUpdates')
        client_queue = asyncio.Queue()
        # Subscribe before reading, so a change landing in between is not lost. At
        # worst it arrives twice, which is harmless for a full snapshot.
        program_selection_subscribers.add(client_queue)
        try:
            yield ProgramSelection.from_ids(await build_params_store.get_program_selection())
            while True:
                yield ProgramSelection.from_ids(await client_queue.get())
        finally:
            program_selection_subscribers.discard(client_queue)

    @strawberry.subscription
    async def ignored_observations_updates(self) -> AsyncGenerator[IgnoredObservations, None]:
        """The ignored observations: the current ones first, then every change."""
        _check_operation_request('ignoredObservationsUpdates')
        client_queue = asyncio.Queue()
        # Subscribe before reading, so a change landing in between is not lost.
        ignored_observations_subscribers.add(client_queue)
        try:
            yield IgnoredObservations.from_ids(ignored_observations.get())
            while True:
                yield IgnoredObservations.from_ids(await client_queue.get())
        finally:
            ignored_observations_subscribers.discard(client_queue)

    @strawberry.subscription
    async def scheduler_events(self) -> AsyncGenerator[SchedulerEvent, None]:
        """Every event the operation Scheduler receives: the recent ones first, oldest first,
        then each new one as it arrives."""
        _check_operation_request('schedulerEvents')
        op_process = process_manager.get_operation_process()
        if op_process is None:
            raise ValueError("No operation process is running: scheduler_events is only available in OPERATION mode.")

        history = op_process.event_history
        with history.subscribe() as client_queue:
            for event in history.snapshot():
                yield SchedulerEvent.from_received_event(event)
            while True:
                yield SchedulerEvent.from_received_event(await client_queue.get())

    @strawberry.subscription
    async def plan_status_updates(self) -> AsyncGenerator[PlanStatusResponse, None]:
        """Whether the operation Scheduler is computing a plan: the current status first,
        then every change, whether the plan was asked for by this or another UI, or by an event."""
        _check_operation_request('planStatusUpdates')
        op_process = process_manager.get_operation_process()
        if op_process is None:
            raise ValueError(
                "No operation process is running: plan_status_updates is only available in OPERATION mode."
            )

        tracker = op_process.plan_status
        with tracker.subscribe() as client_queue:
            yield PlanStatusResponse.from_plan_status(tracker.current)
            while True:
                yield PlanStatusResponse.from_plan_status(await client_queue.get())


@strawberry.type
class Mutation:
    @strawberry.mutation
    async def update_build_params(self, info: strawberry.Info, build_params_input: BuildParametersInput) -> str:
        _check_operation_request('updateBuildParams')
        msg = ''
        try:
            build_params = build_params_input.to_pydantic()
            await build_params_store.set(build_params)
            for queue in build_parameters_subscribers:
                await queue.put(build_params)
            msg += 'Build Parameters updated successful'
            _logger.info(f"Build parameters updated by {_requester(info)}: {build_params}")
        except ValidationError as e:
            msg += f'Error: {e.errors()}'
        return msg

    @strawberry.mutation
    async def decide_plan(self, info: strawberry.Info, proposal_id: str, accept: bool) -> PlanDecision:
        """Accept or discard the proposed plan, for every UI. Fails when that plan is no longer
        waiting: someone else decided on it first, or a newer plan replaced it."""
        _check_operation_request('decidePlan')
        op_process = process_manager.get_operation_process()
        if op_process is None or op_process.engine is None:
            raise ValueError("No operation process is running: decide_plan is only available in OPERATION mode.")
        context = info.context
        user = context.get("user") if isinstance(context, dict) else None
        decided_by = user.name if user is not None else "anonymous"
        _logger.info(f"Plan {proposal_id} {'accept' if accept else 'discard'} requested by {_requester(info)}")
        return await op_process.engine.decide_plan(proposal_id, accept, decided_by)

    @strawberry.mutation
    async def set_program_selection(
        self, info: strawberry.Info, program_ids: list[str], selected: bool
    ) -> ProgramSelection:
        """Check or uncheck these programs for every browser."""
        _check_operation_request('setProgramSelection')
        _logger.info(f"Programs {'selected' if selected else 'deselected'} by {_requester(info)}: {program_ids}")
        deselected = await build_params_store.set_programs_selected(program_ids, selected)
        _broadcast_program_selection(deselected)
        return ProgramSelection.from_ids(deselected)

    @strawberry.mutation
    async def reset_program_selection(self, info: strawberry.Info) -> ProgramSelection:
        """Check every program again, for every browser."""
        _check_operation_request('resetProgramSelection')
        _logger.info(f"Program selection reset by {_requester(info)}")
        deselected = await build_params_store.reset_program_selection()
        _broadcast_program_selection(deselected)
        return ProgramSelection.from_ids(deselected)

    @strawberry.mutation
    async def set_ignored_observations(
        self, info: strawberry.Info, ids: list[str], ignored: bool
    ) -> IgnoredObservations:
        """Ignore, or stop ignoring, these observation or program labels in the next operation plans."""
        _check_operation_request('setIgnoredObservations')
        _logger.info(f"Observations {'ignored' if ignored else 'restored'} by {_requester(info)}: {ids}")
        result = ignored_observations.set_ignored(ids, ignored)
        _broadcast_ignored_observations(result)
        return IgnoredObservations.from_ids(result)

    @strawberry.mutation
    async def reset_ignored_observations(self, info: strawberry.Info) -> IgnoredObservations:
        """Stop ignoring every observation."""
        _check_operation_request('resetIgnoredObservations')
        _logger.info(f"Ignored observations reset by {_requester(info)}")
        result = ignored_observations.reset()
        _broadcast_ignored_observations(result)
        return IgnoredObservations.from_ids(result)


def _broadcast_ignored_observations(ignored: frozenset[str]) -> None:
    for queue in ignored_observations_subscribers:
        queue.put_nowait(ignored)


def _broadcast_program_selection(deselected: frozenset[str]) -> None:
    # No await between the store update and this call, so concurrent changes reach
    # every subscriber in the order the store applied them.
    for queue in program_selection_subscribers:
        queue.put_nowait(deselected)
