# Copyright (c) 2016-2026 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
import asyncio
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo
from typing import final, Optional, FrozenSet, List, Dict, Tuple

from functools import lru_cache

from astropy.time import Time
from lucupy import sky
from lucupy.minimodel import Site, ALL_SITES, Semester, NightIndex
from pydantic import BaseModel, Field, field_validator

from scheduler.core.builder.modes import SchedulerModes
from scheduler.core.components.ranker import RankerName, RankerParameters


__all__ = [
    'SchedulerParameters',
    'build_params_store',
    'BuildParameters',
    'default_operation_start',
    'default_operation_parameters',
    'default_night',
    'night_end',
]


@lru_cache(maxsize=16)
def _twilights(ut_date: date, site: Site) -> Tuple[datetime, datetime]:
    """
    The 12-degree evening and morning twilights, in UT, of the night that ends on ``ut_date``.

    Cached because this is the same astropy sky computation the Collector runs and the
    answer only changes once a day.

    TODO: This data is scattered across the Scheduler, it needs centralization.
    """
    anchor = Time(datetime(ut_date.year, ut_date.month, ut_date.day, 8, tzinfo=UTC))
    eve_12twi, morn_12twi = sky.night_events(anchor, site.location, site.timezone)[3:5]
    return eve_12twi.utc.to_datetime(timezone=UTC), morn_12twi.utc.to_datetime(timezone=UTC)


def _morning_twilight(ut_date: date, site: Site) -> datetime:
    """
    The 12-degree morning twilight, in UT, of the night that ends on ``ut_date``.
    """
    return _twilights(ut_date, site)[1]


def night_end(ut_date: date) -> datetime:
    """
    When the night ending on UT date is over at the last site still observing.
    """
    return max(_morning_twilight(ut_date, site) for site in ALL_SITES)


def default_operation_start(now: Optional[datetime] = None) -> datetime:
    """
    The 08:00 UT anchor of the night an operation build targets when no visibility
    range was given.

    Args:
        now (datetime, optional): the instant to derive the night from. Defaults to the
            real clock. A naive value is read as UT.

    Returns:
        datetime: 08:00 UT on the date whose morning the target night ends.
    """
    now = now or datetime.now(UTC)
    now = now.replace(tzinfo=UTC) if now.tzinfo is None else now.astimezone(UTC)

    anchor_date = now.date()
    if now >= night_end(anchor_date):
        anchor_date += timedelta(days=1)
    return datetime(anchor_date.year, anchor_date.month, anchor_date.day, 8, tzinfo=UTC)


def default_night(site: Site, now: Optional[datetime] = None) -> Tuple[datetime, datetime]:
    """
    The 12-degree evening and morning twilights, in UT, of the night an operation build
    targets by default, ignoring any custom night times in the build parameters.

    Args:
        site (Site): the site whose night to compute.
        now (datetime, optional): the instant to derive the night from. Defaults to the
            real clock.
    """
    return _twilights(default_operation_start(now).date(), site)


def default_operation_parameters(
    now: Optional[datetime] = None, mode: SchedulerModes = SchedulerModes.OPERATION
) -> 'SchedulerParameters':
    """
    Parameters for a real-time (operation or simulation) build that was not given a visibility range.

    The visibility period runs from the target night to the last night of its semester
    (A: February to July, B: August to January).
    """
    start = default_operation_start(now)
    # The semester methods work on local dates, so have to subtract 1 day from UT dates
    semester = Semester.find_semester_from_date((start - timedelta(days=1)).date())
    # end_date is a local date, so add 1 for UT
    end_date = semester.end_date() + timedelta(days=1)
    end = datetime(end_date.year, end_date.month, end_date.day, hour=start.hour, tzinfo=UTC)
    return SchedulerParameters(
        start=start,
        end=end,
        mode=mode,
        semester_visibility=False,
        num_nights_to_schedule=1,
    )


@final
@dataclass
class SchedulerParameters:
    """
    Initial parameters to start the scheduler engine.
    The start parameter represents both the initial local night that is going to be
    schedule and the initial date for the visibility calculation.

    Attributes:
        start (Time): start UT date.
        end (Time): end UT date. Represents the end of the calculated visibility period.
        mode (SchedulerModes): The mode the Scheduler can be executed in. VALIDATION, SIMULATION or OPERATION.
        ranker_parameters (RankerParameters): Parameters that can be toggled in the Ranker to modify score.
        semester_visibility (bool): Overrides the end parameters and extends the visibility period to the end
            of the selected semester in start.
        num_nights_to_schedule (int, optional): Number of nights to schedule. Can't be bigger then the amount of nights
            in the visibility period. Defaults to None.
        programs_list (List[str], optional):  A list of ProgramID that allows a specific selection of programs to run.
            Defaults to None. If None, the default programs list in scheduler/data would be used.
        use_local_visibility: bool: Allow using local calculations instead of parameters
        ranker (RankerName, optional): Which Ranker scores this run. VALIDATION only, so the
            scoring algorithms can be compared side by side. Defaults to None, which uses
            config.ranker.name.
    Examples:
        ```python

           from scheduler.engine import SchedulerParameters, Engine
           params = SchedulerParameters(start=datetime.fromisoformat("2018-10-01 08:00:00"),
                                         end=datetime.fromisoformat("2018-10-03 08:00:00"),
                                         sites=ALL_SITES,
                                         mode=SchedulerModes.VALIDATION,
                                         ranker_parameters=RankerParameters(),
                                         semester_visibility=False,
                                         num_nights_to_schedule=1,
                                         programs_list=programs_list)
        ```
    """

    start: datetime
    end: datetime = None
    sites: FrozenSet[Site] = ALL_SITES
    mode: SchedulerModes = SchedulerModes.OPERATION
    ranker_parameters: RankerParameters = field(default_factory=RankerParameters)
    semester_visibility: bool = True
    num_nights_to_schedule: Optional[int] = None
    programs_list: Optional[List[str]] = None
    # None defers to the global `collector.visibility_strategy` config; an
    # explicit True/False overrides it.
    use_local_visibility: Optional[bool] = None
    # None defers to `config.ranker.name`. VALIDATION only - see __post_init__.
    ranker: Optional[RankerName] = None

    def __post_init__(self):
        # Picking a Ranker per run is a VALIDATION affordance for comparing scoring
        # algorithms side by side. Rejecting it elsewhere rather than ignoring it: the
        # real-time engine hardcodes DefaultRanker, so a silently dropped choice would
        # look like it worked and produce plans scored by something else.
        if self.ranker is not None and self.mode is not SchedulerModes.VALIDATION:
            raise ValueError(
                f'A ranker can only be selected per run in VALIDATION mode, '
                f'not {self.mode.name}. Set config.ranker.name instead.'
            )

        if self.end is not None and self.end > self.start:
            # The semester methods work on local dates, so have to subtract 1 day from UT dates
            self.semesters = frozenset(
                [
                    Semester.find_semester_from_date(self.start - timedelta(days=1)),
                    Semester.find_semester_from_date(self.end - timedelta(days=1)),
                ]
            )
        else:
            self.semesters = frozenset([Semester.find_semester_from_date(self.start - timedelta(days=1))])

        if self.semester_visibility:
            end_date = max(s.end_date() for s in self.semesters)
            # end_date is a local date, so add 1 for UT
            end_date += timedelta(days=1)
            ut_hr = self.start.hour
            self.end_vis = datetime(end_date.year, end_date.month, end_date.day, hour=ut_hr, tzinfo=ZoneInfo("UTC"))
            if self.end is None:
                diff = 1
            else:
                diff = (self.end - self.start).days + 1

            self.num_nights_to_schedule = diff
            self.night_indices = frozenset(NightIndex(idx) for idx in range(diff))
        else:
            if not self.num_nights_to_schedule:
                raise ValueError("num_nights_to_schedule can't be None when visibility is given by end date")
            self.night_indices = frozenset(NightIndex(idx) for idx in range(self.num_nights_to_schedule))
            self.end_vis = self.end

    @staticmethod
    def from_json(received_params: dict) -> 'SchedulerParameters':
        return SchedulerParameters(
            datetime.fromisoformat(received_params['startTime']),
            datetime.fromisoformat(received_params['endTime']),
            frozenset([Site[received_params['sites'][0]]]) if len(received_params['sites']) < 2 else ALL_SITES,
            SchedulerModes[received_params['schedulerMode']],
            RankerParameters(
                thesis_factor=float(received_params['rankerParameters']['thesisFactor']),
                power=int(received_params['rankerParameters']['power']),
                wha_power=float(received_params['rankerParameters']['whaPower']),
                met_power=float(received_params['rankerParameters']['metPower']),
                vis_power=float(received_params['rankerParameters']['visPower']),
            ),
            received_params['semesterVisibility'],
            received_params['numNightsToSchedule'],
            None,
            # Absent in payloads written before the ranker became
            # selectable, so fall back to config.ranker.name.
            ranker=(RankerName[received_params['ranker'].upper()] if received_params.get('ranker') else None),
        )

    def __str__(self) -> str:
        return (
            "Scheduler Parameters:\n"
            + f"├─start: {self.start}\n"
            + f"├─end: {self.end}\n"
            + f"├─sites: {', '.join([site.name for site in self.sites])}\n"
            + f"├─mode: {self.mode}\n"
            + f"├─semester_visibility: {self.semester_visibility}\n"
            + f"├─num_nights_to_schedule: {self.num_nights_to_schedule}\n"
            + f"└─ranker_parameters: {self.ranker_parameters}"
        )


class NightTimes(BaseModel):
    night_start: datetime | None = None
    night_end: datetime | None = None

    def start_time(self) -> Time:
        return Time(self.night_start, scale="utc")

    def end_time(self) -> Time:
        return Time(self.night_end, scale="utc")


class BuildParameters(BaseModel):
    """
    Build parameters are the set of options that can modified the schedule creation.
    Usually they affect the Collector build process in the SCP.

    night_start (datetime): Modify the start of the night, instead of evening twilight use this date.
    night_end (datetime): Modify the end of the night, instead of morning twilight use this date.
    visibility_start (datetime): Date the visibility calculation start. Inclusive.
    visibility_end (datetime): Date the visibility calculation end. Inclusive.
        Max date should be the semester end.
    visibility_nights (int): Instead of a visibility_end, how many days past the
        visibility start the calculation runs. Capped at the semester end.
    simulated_now (datetime): Pretend the clock reads this instant. Leave unset outside
        testing; see `reference_time`.
    """

    night_times: Dict[Site, NightTimes] | None = None
    visibility_start: datetime | None = None
    visibility_end: datetime | None = None
    visibility_nights: int | None = Field(default=None, ge=1)
    program_list: List[str] | None = None
    simulated_now: datetime | None = None
    # Stamped when these parameters are built, which is what `simulated_now` advances from.
    # Not settable through the API: it is the anchor, not an input.
    set_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    def is_customized(self) -> bool:
        """
        Whether anything here points the build away from a plain real-time run tonight.

        When nothing is set the scheduler runs against the real clock. Once something is,
        the plan covers a night that is not the one the clock is in, and consumers must take
        their sense of "now" from these parameters instead (see
        ODBEventHandler._reference_time). ``set_at`` is excluded: it is stamped on every
        construction and says nothing about intent. So is ``visibility_nights``: it only
        shortens the visibility period, and the night is still tonight.
        """
        return any(
            (
                self.night_times,
                self.visibility_start,
                self.visibility_end,
                self.program_list,
                self.simulated_now,
            )
        )

    def reference_time(self) -> datetime | None:
        """
        ``simulated_now`` advanced by the real time elapsed since it was set, or None when it
        was not set.

        Scheduling a past night from a live ODB is otherwise untestable: the plan's visits
        sit in that night while the clock reads today, so nothing the ODB reports ever lines
        up with what the plan expects, and events stamped with the real time land tens of
        thousands of timeslots past evening twilight.
        """
        if self.simulated_now is None:
            return None
        return self.simulated_now + (datetime.now(UTC) - self.set_at)

    def program_date(self) -> date | None:
        """
        The night these build parameters target, used to filter programs by the
        date they were active instead of by today.

        Returns
            date | None: `visibility_start` if given, else the earliest night start,
            else None when nothing was set (callers should fall back to today).
        """
        if self.visibility_start is not None:
            return self.visibility_start.date()
        night_starts = [
            nt.night_start for nt in (self.night_times or {}).values() if nt is not None and nt.night_start is not None
        ]
        return min(night_starts).date() if night_starts else None

    def resolve_visibility_end(self, start: datetime, default_end: datetime) -> datetime:
        """
        Where the visibility calculation ends for a build starting at ``start``.

        Args:
            start (datetime): the visibility start used for the build.
            default_end (datetime): the end used when nothing here sets one, the
                semester end for an operation build.

        Returns
            datetime: ``visibility_end`` if given, else ``visibility_nights`` days
            after ``start`` but no later than ``default_end``, else ``default_end``.
        """
        if self.visibility_end is not None:
            return self.visibility_end
        if self.visibility_nights is not None:
            return min(start + timedelta(days=self.visibility_nights), default_end)
        return default_end

    def get_night_times(self) -> Dict[Site, Tuple[Time | None, Time | None]]:
        """
        Returns
           Dict[Site, Tuple[Time | None, Time | None]]: the nighttime for both sites in astropy time.
           Either value can be None if not provided.
        """
        if self.night_times is None:
            return {}
        return {
            site: (
                nt.start_time() if nt.night_start is not None else None,
                nt.end_time() if nt.night_end is not None else None,
            )
            for site, nt in self.night_times.items()
            if nt is not None
        }

    @field_validator("simulated_now")
    @classmethod
    def _as_utc(cls, v: datetime | None) -> datetime | None:
        return v if v is None or v.tzinfo else v.replace(tzinfo=UTC)


class BuildParamsStore:
    """
    Control access concurrency for BuildParameters.

    Also holds the operation program selection, shared by every browser editing it.
    It is kept apart from the BuildParameters: toggling a program changes what every
    browser shows, but the build only takes the list once someone sends it.

    The selection holds the programs the operators unchecked rather than the ones
    they checked: the available list changes with the night and the ODB, and a
    program nobody has seen yet must start checked, as it does in the UI. Changes
    are applied per program, so two operators toggling different programs both keep
    their change instead of the last one overwriting the other.
    """

    def __init__(self) -> None:
        self._params = BuildParameters()
        self._deselected_programs: FrozenSet[str] = frozenset()

        self._lock = asyncio.Lock()

    async def get(self) -> BuildParameters:
        async with self._lock:
            return self._params

    async def set(self, params: BuildParameters) -> None:
        async with self._lock:
            self._params = params

    async def get_program_selection(self) -> FrozenSet[str]:
        """The programs unchecked in the selector."""
        async with self._lock:
            return self._deselected_programs

    async def set_programs_selected(self, program_ids: List[str], selected: bool) -> FrozenSet[str]:
        async with self._lock:
            if selected:
                self._deselected_programs = self._deselected_programs.difference(program_ids)
            else:
                self._deselected_programs = self._deselected_programs.union(program_ids)
            return self._deselected_programs

    async def reset_program_selection(self) -> FrozenSet[str]:
        """Everything checked again."""
        async with self._lock:
            self._deselected_programs = frozenset()
            return self._deselected_programs


build_params_store = BuildParamsStore()  # Singleton
