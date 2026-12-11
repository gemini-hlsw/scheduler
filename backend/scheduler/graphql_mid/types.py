# Copyright (c) 2016-2024 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause

from datetime import datetime, timedelta, date
from enum import Enum
from typing import Callable, List, FrozenSet, Optional
from zoneinfo import ZoneInfo

import astropy.units as u
import strawberry  # noqa
from typing import Annotated, Union
from strawberry.scalars import JSON  # noqa

from lucupy.minimodel import Band, Site, VariantSnapshot, Conditions, Program, ProgramID

from scheduler.clients.gpp import explore_observation_url
from scheduler.core.calculations.moon import moon_altitudes, moon_phase
from scheduler.core.events.queue import NightlyTimeline, ReceivedEvent, PlanState, PlanStatus
from scheduler.core.plans import Plan, Plans, Visit, NightStats
from scheduler.core.statscalculator import RunSummary
from scheduler.graphql_mid.scalars import SObservationID
from scheduler.services.plan_archive import PlanStatus as StoredPlanStatus
from scheduler.config import config

# Finds a plan's programs, e.g. Collector.get_program, to link visits to Explore.
ProgramLookup = Callable[[ProgramID], Optional[Program]]


@strawberry.type
class SNightStats:
    """Night stats to display in the UI"""

    plan_score: float
    n_toos: int
    completion_fraction: JSON
    program_completion: JSON

    @staticmethod
    def from_computed_night_stats(ns: NightStats) -> 'SNightStats':
        return SNightStats(
            plan_score=ns.plan_score,
            n_toos=ns.n_toos,
            completion_fraction=ns.completion_fraction,
            program_completion=ns.program_completion,
        )


@strawberry.type
class SRunSummary:
    summary: JSON
    metrics_per_band: JSON

    @staticmethod
    def from_computed_run_summary(summary: RunSummary) -> 'SRunSummary':
        return SRunSummary(summary=summary.summary, metrics_per_band=summary.metrics_per_band)


@strawberry.type
class SConditions:
    iq: str
    cc: str
    wv: str
    # Only weather has wind: None for an observation's required Conditions.
    wind_speed: Optional[float] = None  # m/s
    wind_direction: Optional[float] = None  # degrees

    @staticmethod
    def from_computed_conditions(variant: VariantSnapshot | Conditions):
        if isinstance(variant, VariantSnapshot):
            return SConditions(
                iq=variant.iq.name,
                cc=variant.cc.name,
                wv=variant.wv.name,
                wind_speed=float(variant.wind_spd.to_value(u.m / u.s)),
                wind_direction=float(variant.wind_dir.deg),
            )
        return SConditions(iq=variant.iq.name, cc=variant.cc.name, wv=variant.wv.name)


@strawberry.type
class SRequiredConditions:
    """
    Conditions required by an observation. Unlike SConditions, these include sky background and water vapor.
    """

    iq: str
    cc: str
    sb: str
    wv: str

    @staticmethod
    def from_computed_conditions(conditions: Conditions) -> 'SRequiredConditions':
        return SRequiredConditions(
            iq=conditions.iq.name, cc=conditions.cc.name, sb=conditions.sb.name, wv=conditions.wv.name
        )


@strawberry.type
class VisibleInterval:
    """A contiguous window of visibility, in UTC."""

    start: datetime
    end: datetime


@strawberry.type
class SVisit:
    """
    Represents a visit as part of a nightly Plan at a Site.
    """

    start_time: datetime
    end_time: datetime
    obs_id: SObservationID
    targets: List[str]
    atom_start_idx: int
    atom_end_idx: int
    altitude: List[float]
    instrument: str
    fpu: str
    disperser: str
    filters: List[str]
    required_conditions: SRequiredConditions
    obs_class: str
    score: float
    peak_score: float
    completion: str
    atom_times: List[int]
    step_start: Optional[int]
    step_end: Optional[int]
    # The program band, 1 to 4. Null when the observation has none (BAND5 is lucupy's "no band").
    band: Optional[int]
    # The observation's page in Explore. Null outside the ODB, or when the plan was
    # serialized without a way to find the program's ODB id.
    explore_url: Optional[str] = None
    # The consecutive AND group the visit belongs to. Visits sharing a group_id have to be
    # done together. Null when the observation was scheduled on its own.
    group_id: Optional[str] = None
    group_name: Optional[str] = None
    # When the observation is allowed to be observed this night (sky brightness, airmass / hour
    # angle, timing windows), and how many of those minutes are left from the visit's start.
    # Null when the target info was not available.
    visible_windows: Optional[List[VisibleInterval]] = None
    remaining_visible_minutes: Optional[int] = None

    @staticmethod
    def from_computed_visit(
        visit: Visit, alt_degs: List[float], program_lookup: Optional[ProgramLookup] = None
    ) -> 'SVisit':
        utc = ZoneInfo('UTC')
        end_time = visit.start_time + timedelta(minutes=visit.time_slots * config.collector.time_slot_length)
        # Each accessor rescans the sequence's resources, so resolve them once.
        instrument = visit.observation.instrument()
        fpu = visit.observation.fpu()
        disperser = visit.observation.disperser()
        filters = visit.observation.filters()
        targets = [target.name for target in visit.observation.targets]
        # The observation only knows its program by reference label; Explore wants the ODB id.
        program = program_lookup(visit.observation.belongs_to) if program_lookup is not None else None
        explore_url = (
            explore_observation_url(program.internal_id, visit.observation.internal_id) if program is not None else None
        )

        step_start = visit.step_start_idx + 1 if visit.step_start_idx is not None else -1
        step_end = step_start + visit.step_count - 1 if visit.step_count is not None else -1

        visible_windows = None
        remaining_visible_minutes = None
        if visit.visible_windows is not None:
            visible_windows = [
                VisibleInterval(start=s.astimezone(utc), end=e.astimezone(utc)) for s, e in visit.visible_windows
            ]
            remaining = sum(
                (e - max(s, visit.start_time) for s, e in visit.visible_windows if e > visit.start_time),
                timedelta(),
            )
            remaining_visible_minutes = int(remaining.total_seconds() // 60)

        return SVisit(
            start_time=visit.start_time.astimezone(utc),
            end_time=end_time.astimezone(utc),
            obs_id=visit.observation.id,
            targets=targets,
            atom_start_idx=visit.atom_start_idx,
            atom_end_idx=visit.atom_end_idx,
            altitude=alt_degs,
            instrument=instrument.id if instrument is not None else 'None',
            # GMOS FPUs are barcodes, which only resource selection needs: show their common name.
            fpu=(fpu.description or fpu.id) if fpu is not None else 'None',
            disperser=disperser.id if disperser is not None else 'None',
            filters=[f.id for f in filters] if filters is not None else [],
            required_conditions=SRequiredConditions.from_computed_conditions(visit.observation.constraints.conditions),
            score=visit.score,
            peak_score=visit.peak_score,
            obs_class=visit.observation.obs_class.name,
            completion=visit.completion,
            atom_times=visit.atom_times,
            step_start=step_start,
            step_end=step_end,
            band=SVisit._band_number(visit.observation.band),
            explore_url=explore_url,
            group_id=visit.group_id,
            group_name=visit.group_name,
            visible_windows=visible_windows,
            remaining_visible_minutes=remaining_visible_minutes,
        )

    @staticmethod
    def _band_number(band: Optional[Band]) -> Optional[int]:
        return None if band is None or band == Band.BAND5 else int(band)


@strawberry.type
class SPlan:
    """
    A nightly Plan for a specific site.
    """

    site: strawberry.enum(Site)
    start_time: datetime
    end_time: datetime
    visits: List[SVisit]
    night_stats: SNightStats
    night_conditions: SConditions

    @staticmethod
    def from_computed_plan(plan: Plan, program_lookup: Optional[ProgramLookup] = None) -> 'SPlan':
        utc = ZoneInfo('UTC')
        return SPlan(
            site=plan.site,
            start_time=plan.start.astimezone(utc),
            end_time=plan.end.astimezone(utc),
            visits=[
                SVisit.from_computed_visit(visit, alt, program_lookup) for visit, alt in zip(plan.visits, plan.alt_degs)
            ],
            night_stats=SNightStats.from_computed_night_stats(plan.night_stats),
            night_conditions=SConditions.from_computed_conditions(plan.conditions),
        )


@strawberry.type
class SPlans:
    """
    For a given night, a collection of Plan for each Site.
    """

    # TODO: Change this to date in UTC
    night_idx: int
    plans_per_site: List[SPlan]

    @staticmethod
    def from_computed_plans(
        plans: Plans, sites: FrozenSet[Site], program_lookup: Optional[ProgramLookup] = None
    ) -> 'SPlans':
        return SPlans(
            night_idx=plans.night_idx,
            plans_per_site=[SPlan.from_computed_plan(plans[site], program_lookup) for site in sites],
        )

    def for_site(self, site: Site) -> 'SPlans':
        return SPlans(
            night_idx=self.night_idx,
            plans_per_site=[plans for plans in self.plans_per_site if plans is not None and plans.site == site],
        )


@strawberry.type
class Event:
    site: Site
    time: datetime
    description: str


@strawberry.type
class STimestats:
    night_length: int
    observed: int
    scheduled: int
    weather: int
    fault: int
    closed: int
    unscheduled: int


@strawberry.type
class STimeLossWindow:
    start: datetime
    end: Optional[datetime]
    loss_type: str


@strawberry.type
class STimelineEntry:
    start_time_slots: int
    event: Event
    plan: SPlan
    timeloss_windows: List[STimeLossWindow]
    timestats: STimestats


@strawberry.type
class SAltitudePoint:
    time: datetime
    altitude: float


# How far past the twilights the moon altitude is computed: beyond the margin the UI plots around the night.
MOON_ALTITUDE_MARGIN = timedelta(hours=1)


@strawberry.type
class TimelineEntriesBySite:
    site: Site
    time_entries: List[STimelineEntry]
    eve_twilight: datetime
    morn_twilight: datetime
    # The custom start and end of night, when the night does not run between the twilights.
    night_start: Optional[datetime] = None
    night_end: Optional[datetime] = None
    # The moon's altitude in degrees, every 5 minutes from an hour before evening twilight to an hour after
    # morning twilight.
    moon_altitude: List[SAltitudePoint] = strawberry.field(default_factory=list)
    # At the middle of the night: the illuminated fraction, from 0 (new) to 1 (full), and whether it is waxing.
    moon_illumination: Optional[float] = None
    moon_waxing: Optional[bool] = None


@strawberry.type
class SNightInTimeline:
    night_index: int
    time_entries_by_site: List[TimelineEntriesBySite]


@strawberry.type
class SNightTimelines:
    night_timeline: List[SNightInTimeline]

    @staticmethod
    def from_computed_stitched_timelines(
        timeline: NightlyTimeline, program_lookup: Optional[ProgramLookup] = None
    ) -> 'SNightTimelines':
        timelines = []
        for n_idx in timeline.stitched_timeline:
            s_timeline_entries = []
            for site in timeline.stitched_timeline[n_idx]:
                s_entries = []
                # eve_twi = timeline.stitched_timeline[n_idx][site][0].event.time
                # morn_twi = timeline.stitched_timeline[n_idx][site][-1].event.time
                # time_losses = timeline.time_losses[n_idx][site]
                for entry in timeline.stitched_timeline[n_idx][site]:
                    if entry.plan_generated is None:
                        continue
                    e = STimelineEntry(
                        start_time_slots=int(entry.start_time_slot),
                        event=Event(
                            site=entry.event.site if entry.event.site is not None else site,
                            time=entry.event.time
                            if entry.event.time is not None
                            else timeline.night_length[n_idx][site].start,
                            description=entry.event.description,
                        ),
                        plan=SPlan.from_computed_plan(entry.plan_generated, program_lookup),
                        timeloss_windows=entry.timeloss_windows,
                        timestats=entry.timestats,
                    )
                    s_entries.append(e)
                # The real twilights, so the UI can draw every plan of the night on the same axis
                # whatever its start; the plan's own time grid if they were not recorded.
                twilights = timeline.twilights.get(n_idx, {}).get(site, timeline.night_length[n_idx][site])
                moon_illumination, moon_waxing = moon_phase(
                    site, twilights.start + (twilights.end - twilights.start) / 2
                )
                night_start, night_end = timeline.custom_night_times.get(n_idx, {}).get(site, (None, None))
                te = TimelineEntriesBySite(
                    site=site,
                    time_entries=s_entries,
                    eve_twilight=twilights.start,
                    morn_twilight=twilights.end,
                    night_start=night_start,
                    night_end=night_end,
                    moon_altitude=[
                        SAltitudePoint(time=t, altitude=alt)
                        for t, alt in moon_altitudes(
                            site,
                            twilights.start - MOON_ALTITUDE_MARGIN,
                            twilights.end + MOON_ALTITUDE_MARGIN,
                        )
                    ],
                    moon_illumination=moon_illumination,
                    moon_waxing=moon_waxing,
                )
                s_timeline_entries.append(te)
            sn = SNightInTimeline(night_index=n_idx, time_entries_by_site=s_timeline_entries)
            timelines.append(sn)
        return SNightTimelines(night_timeline=timelines)


@strawberry.type
class NewNightPlans:
    night_plans: SNightTimelines
    plans_summary: SRunSummary


@strawberry.type
class NewPlansRT:
    night_plans: SPlans


@strawberry.type
class NightPlansError:
    error: str


@strawberry.type
class NightPlansWithEvent:
    night_plans: SPlans
    event: str


@strawberry.type
class ProposedNightPlans:
    """
    A plan computed on top of the one in effect, waiting for someone to accept or discard it.

    Every UI gets the same proposal; the first decision (decidePlan) settles it for all of them
    and is announced with PlanDecision. Until then the plan in effect is the last NewNightPlans.
    """

    proposal_id: str
    night_plans: SNightTimelines
    plans_summary: SRunSummary


@strawberry.type
class PlanDecision:
    """
    A proposed plan was accepted (it is now the plan in effect) or discarded (the plan in effect
    stays), by `decided_by`.
    """

    proposal_id: str
    accepted: bool
    decided_by: str


NightPlansResponse = Annotated[Union[NewNightPlans, NightPlansError], strawberry.union("NightPlansResponse")]

NightPlansResponseRT = Annotated[
    Union[NightPlansResponse, NewPlansRT, NightPlansWithEvent, ProposedNightPlans, PlanDecision],
    strawberry.union("NightPlansResponseRT"),
]


@strawberry.type
class NewScheduleSuccess:
    """
    Success response for creating a new schedule.
    """

    success: bool


@strawberry.type
class NewScheduleError:
    """
    Error response for creating a new schedule.
    """

    error: str


@strawberry.type
class ChangeOriginSuccess:
    """
    Success response for creating a new schedule.
    """

    from_origin: str
    to_origin: str


@strawberry.type
class SourceFileHandlerResponse:
    """
    Error response for missing implementation from
    files in a service.
    """

    service: str
    loaded: bool
    msg: str


NewScheduleResponse = NewScheduleSuccess | NewScheduleError

# CC = strawberry.enum(CloudCover)


@strawberry.type
class RankerParameters:
    """
    Ranker Parameters used for modifying the scoring algorithm in the Ranker
    component. These are only used on Multi Night modes: VALIDATION and SIMULATION.
    """

    thesis_factor: Optional[float] = 1.1
    power: Optional[int] = 2
    met_power: Optional[float] = 1.0
    vis_power: Optional[float] = 1.0
    wha_power: Optional[float] = 1.0
    air_power: Optional[float] = 0.0


@strawberry.type
class EventsAddedSuccess:
    """
    Success response for creating a new schedule.
    """

    success: bool
    added_event: str


@strawberry.type
class EventsAddedError:
    """
    Error response for creating a new schedule.
    """

    error: str


@strawberry.type
class Version:
    version: str
    changelog: List[str]


EventsAddedResponse = EventsAddedSuccess | EventsAddedError

# Imported here, not at the top: scheduler.engine imports engineRT, which imports this module.
from scheduler.engine.params import BuildParameters, NightTimes  # noqa: E402


@strawberry.experimental.pydantic.input(model=NightTimes, all_fields=True)
class NightTimesInput:
    pass


@strawberry.input
class SiteNightTimesEntry:
    site: strawberry.enum(Site)
    night_times: NightTimesInput


@strawberry.experimental.pydantic.input(model=BuildParameters)
class BuildParametersInput:
    night_times: Optional[List[SiteNightTimesEntry]] = None
    visibility_start: strawberry.auto
    visibility_end: strawberry.auto
    visibility_nights: strawberry.auto
    program_list: strawberry.auto
    simulated_now: strawberry.auto

    def to_pydantic(self) -> BuildParameters:
        """Convert to Pydantic model"""
        night_times_dict = None
        if self.night_times:
            night_times_dict = {
                Site(entry.site): NightTimes(
                    night_start=entry.night_times.night_start, night_end=entry.night_times.night_end
                )
                for entry in self.night_times
            }

        # `set_at` is deliberately not taken from the input: it is stamped now, so
        # `simulated_now` advances from the moment these parameters were submitted.
        return BuildParameters(
            night_times=night_times_dict,
            visibility_start=self.visibility_start,
            visibility_end=self.visibility_end,
            visibility_nights=self.visibility_nights,
            program_list=self.program_list,
            simulated_now=self.simulated_now,
        )


@strawberry.type
class NightTimesResponse:
    site: str
    start: Optional[datetime]
    end: Optional[datetime]


@strawberry.type
class SiteNight:
    """The night a site's plans are computed for, in UTC."""

    site: strawberry.enum(Site)
    start: datetime
    end: datetime


@strawberry.type
class BuildParametersResponse:
    night_times: Optional[List[NightTimesResponse]]
    visibility_start: Optional[datetime]
    visibility_end: Optional[datetime]
    program_list: Optional[List[str]]
    visibility_nights: Optional[int] = None
    # The anchor as submitted. `reference_time` advances past it, so reading this back
    # tells you what was set, not what the handler currently considers "now".
    simulated_now: Optional[datetime] = None


@strawberry.type
class SchedulerEvent:
    """An event the operation Scheduler received, and whether it computed a new plan for it."""

    id: str
    received_at: datetime
    event_type: str
    sites: List[strawberry.enum(Site)]
    event_time: Optional[datetime]
    description: str
    triggered_plan: bool

    @staticmethod
    def from_received_event(event: ReceivedEvent) -> 'SchedulerEvent':
        return SchedulerEvent(
            id=event.id,
            received_at=event.received_at,
            event_type=event.event_type,
            sites=list(event.sites),
            event_time=event.event_time,
            description=event.description,
            triggered_plan=event.triggered_plan,
        )


SPlanState = strawberry.enum(PlanState, name='PlanState')


@strawberry.type
class PlanStatusResponse:
    """Whether the operation Scheduler is computing a plan, whoever triggered it."""

    state: SPlanState
    since: datetime
    event_description: Optional[str]
    requested_by_user: bool
    last_finished_at: Optional[datetime]
    last_duration_seconds: Optional[float]
    last_error: Optional[str]

    @staticmethod
    def from_plan_status(status: PlanStatus) -> 'PlanStatusResponse':
        return PlanStatusResponse(
            state=status.state,
            since=status.since,
            event_description=status.event_description,
            requested_by_user=status.requested_by_user,
            last_finished_at=status.last_finished_at,
            last_duration_seconds=status.last_duration_seconds,
            last_error=status.last_error,
        )


@strawberry.type
class AvailableProgram:
    id: str
    ref_label: str


@strawberry.type
class ProgramSelection:
    """The shared operation program selection. Any program not listed is selected."""

    deselected: List[str]

    @staticmethod
    def from_ids(deselected: FrozenSet[str]) -> 'ProgramSelection':
        return ProgramSelection(deselected=sorted(deselected))


@strawberry.type
class IgnoredObservations:
    """The observation and program labels the operation plans leave out, shared by every browser."""

    ignored: List[str]

    @staticmethod
    def from_ids(ignored: FrozenSet[str]) -> 'IgnoredObservations':
        return IgnoredObservations(ignored=sorted(ignored))


@strawberry.type
class IgnorableObservation:
    """An observation the operation Collector loaded, for the ignore search."""

    id: str
    program_id: str
    title: str


@strawberry.type
class VisibilityAggregatorStatus:
    """Current state of the background visibility-aggregator cron."""

    active: bool
    stale: bool
    holder: Optional[str]
    started_at: Optional[str]
    heartbeat_at: Optional[str]
    finished_at: Optional[str]
    detail: Optional[str]  # JSON-encoded progress detail
    # Parsed out of `detail`. All null outside the phases that report progress.
    phase: Optional[str] = None
    progress_current: Optional[int] = None
    progress_total: Optional[int] = None
    progress_unit: Optional[str] = None  # "targets" / "nights"
    elapsed_seconds: Optional[float] = None
    eta_seconds: Optional[float] = None

    @staticmethod
    def from_service(status) -> 'VisibilityAggregatorStatus':
        return VisibilityAggregatorStatus(
            active=status.active,
            stale=status.stale,
            holder=status.holder,
            started_at=status.started_at,
            heartbeat_at=status.heartbeat_at,
            finished_at=status.finished_at,
            detail=status.detail,
            phase=status.phase,
            progress_current=status.progress_current,
            progress_total=status.progress_total,
            progress_unit=status.progress_unit,
            elapsed_seconds=status.elapsed_seconds,
            eta_seconds=status.eta_seconds,
        )


# --- Visibility coverage ----------------------------------------------------
#
# Only reference labels (`G-…`) appear on the wire. The ODB GIDs (`o-…`, `p-…`)
# are matching keys internal to the visibility_status services: an operator
# cannot look one up, so no field here exposes one.


@strawberry.enum
class ObservationStatus(Enum):
    """Whether an observation's visibility is stored, stale, absent, or N/A."""

    STORED = "STORED"
    PENDING = "PENDING"  # ODB inputs changed; awaiting recomputation
    MISSING = "MISSING"
    SKIPPED = "SKIPPED"  # can never be stored (e.g. non-sidereal)


@strawberry.type
class GroupCoverage:
    """Coverage counts for one group.

    ``key`` is the program label under `perProgram` and the site key under
    `perSite`.
    """

    key: str
    expected: int
    stored: int
    pending: int
    missing: int
    skipped: int

    @staticmethod
    def from_service(group) -> 'GroupCoverage':
        return GroupCoverage(
            key=group.key,
            expected=group.expected,
            stored=group.stored,
            pending=group.pending,
            missing=group.missing,
            skipped=group.skipped,
        )


@strawberry.type
class VisibilityCoverage:
    """Whether the Sight DB holds visibility for everything the ODB expects."""

    night_date: Optional[date]
    odb_read_at: Optional[datetime]
    expected: int
    stored: int
    pending: int
    missing: int
    skipped: int
    is_complete: bool
    # False when the ODB change probe failed, so `pending` is not authoritative.
    pending_known: bool
    per_program: List[GroupCoverage]
    per_site: List[GroupCoverage]

    @staticmethod
    def from_service(summary) -> 'VisibilityCoverage':
        return VisibilityCoverage(
            night_date=summary.night_date,
            odb_read_at=summary.odb_read_at,
            expected=summary.expected,
            stored=summary.stored,
            pending=summary.pending,
            missing=summary.missing,
            skipped=summary.skipped,
            is_complete=summary.is_complete,
            pending_known=summary.pending_known,
            per_program=[GroupCoverage.from_service(g) for g in summary.per_program],
            per_site=[GroupCoverage.from_service(g) for g in summary.per_site],
        )


@strawberry.type
class ObservationCoverage:
    """One observation's coverage on the night being examined."""

    observation_id: str  # reference label, e.g. G-2026A-0001-Q-0001
    program_label: str
    site: Optional[str]
    target_name: Optional[str]
    status: ObservationStatus
    # Why the status is what it is, as a token the UI renders in words (see
    # services/visibility_status/reasons.py). Null only for STORED.
    reason: Optional[str]

    @staticmethod
    def from_service(row) -> 'ObservationCoverage':
        return ObservationCoverage(
            observation_id=row.observation_id,
            program_label=row.program_label,
            site=row.site,
            target_name=row.target_name,
            status=ObservationStatus(row.status),
            reason=row.reason,
        )


@strawberry.type
class ObservationCoveragePage:
    observations: List[ObservationCoverage]
    total: int
    night_date: Optional[date]
    odb_read_at: Optional[datetime]

    @staticmethod
    def from_service(page) -> 'ObservationCoveragePage':
        return ObservationCoveragePage(
            observations=[ObservationCoverage.from_service(o) for o in page.observations],
            total=page.total,
            night_date=page.night_date,
            odb_read_at=page.odb_read_at,
        )


@strawberry.type
class VisibleObservation:
    """What is observable for one observation on one night."""

    observation_id: str
    site: str
    target_name: Optional[str]
    night_date: date
    remaining_minutes: int  # over the whole night
    remaining_minutes_from_now: int  # only what is still ahead
    intervals: List[VisibleInterval]

    @staticmethod
    def from_service(observation) -> 'VisibleObservation':
        return VisibleObservation(
            observation_id=observation.observation_id,
            site=observation.site,
            target_name=observation.target_name,
            night_date=observation.night_date,
            remaining_minutes=observation.remaining_minutes,
            remaining_minutes_from_now=observation.remaining_minutes_from_now,
            intervals=[VisibleInterval(start=i.start, end=i.end) for i in observation.intervals],
        )


@strawberry.type
class VisibleObservationsPage:
    site: str
    night_date: date
    observations: List[VisibleObservation]
    total: int
    # Summed over this page only, not the whole night.
    total_remaining_minutes: int

    @staticmethod
    def from_service(page) -> 'VisibleObservationsPage':
        return VisibleObservationsPage(
            site=page.site,
            night_date=page.night_date,
            observations=[VisibleObservation.from_service(o) for o in page.observations],
            total=page.total,
            total_remaining_minutes=page.total_remaining_minutes,
        )


SGeneratedPlanStatus = strawberry.enum(StoredPlanStatus, name='GeneratedPlanStatus')


@strawberry.type
class GeneratedPlanNight:
    """A night with stored plans."""

    night_date: date
    plan_count: int


@strawberry.type
class GeneratedPlanSummary:
    """A stored plan without its content: what triggered it and what became of it."""

    id: int
    created_at: datetime
    # The scheduler mode of the server that made it: operation or simulation.
    mode: str
    app_version: str
    night_date: Optional[date]
    event_type: str
    event_description: str
    event_time: datetime
    event_site: Optional[str]
    status: SGeneratedPlanStatus
    proposal_id: Optional[str]
    decided_by: Optional[str]
    decided_at: Optional[datetime]

    @staticmethod
    def from_row(row) -> 'GeneratedPlanSummary':
        return GeneratedPlanSummary(
            id=row.id,
            created_at=row.created_at,
            mode=row.mode,
            app_version=row.app_version,
            night_date=row.night_date,
            event_type=row.event_type,
            event_description=row.event_description,
            event_time=row.event_time,
            event_site=row.event_site,
            status=StoredPlanStatus(row.status),
            proposal_id=row.proposal_id,
            decided_by=row.decided_by,
            decided_at=row.decided_at,
        )


from scheduler.services.environment.simulation_weather import AssignedWeatherChange, WeatherChangeKind  # noqa: E402

SimWeatherChangeKind = strawberry.enum(
    WeatherChangeKind,
    name='SimWeatherChangeKind',
    description='What a simulation run does with a weather change.',
)


@strawberry.type
class SimWeatherChange:
    """
    A weather change of a simulation run, and what the run will do with it: the night it starts,
    a new plan during a night, or nothing. IQ, CC and WV are percentiles as fractions.
    """

    site: strawberry.enum(Site)
    time: datetime
    # The night of the file it was read from, after any alignment, as a local date.
    local_night: Optional[date]
    iq: float
    cc: float
    wv: float
    wind_direction: float
    wind_speed: float
    kind: SimWeatherChangeKind
    # The run's night (0 is the first), when it is used.
    night_index: Optional[int]
    note: str

    @staticmethod
    def from_assigned(a: AssignedWeatherChange) -> 'SimWeatherChange':
        change, variant = a.change, a.change.variant
        return SimWeatherChange(
            site=change.site,
            time=change.time,
            local_night=change.local_night,
            iq=float(variant.iq.value),
            cc=float(variant.cc.value),
            wv=float(variant.wv.value),
            wind_direction=float(variant.wind_dir.to_value(u.deg)),
            wind_speed=float(variant.wind_spd.to_value(u.m / u.s)),
            kind=a.kind,
            night_index=int(a.night_idx) if a.night_idx is not None else None,
            note=a.note,
        )
