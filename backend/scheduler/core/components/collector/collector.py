# Copyright (c) 2016-2024 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
import asyncio
from dataclasses import dataclass, field
from inspect import isclass
from typing import Callable, ClassVar, Dict, FrozenSet, Iterable, List, Optional, Tuple, Type, final
from datetime import datetime, timedelta, timezone

import astropy.units as u
import numpy as np

from astropy.time import Time, TimeDelta

from lucupy.minimodel import (
    ALL_SITES,
    NightIndex,
    NightIndices,
    Observation,
    ObservationID,
    ObservationClass,
    Program,
    ProgramID,
    ProgramTypes,
    Semester,
    Site,
    Target,
    TimeslotIndex,
    QAState,
    ObservationStatus,
    Group,
    ResourceType,
    TooType,
)
from lucupy.timeutils import time2slots
from lucupy.types import Day, ZeroTime

from scheduler.config import config
from scheduler.core.calculations.nightevents import NightEvents
from scheduler.core.calculations.targetinfo import TargetInfoMap, TargetInfoNightIndexMap
from scheduler.core.components.base import SchedulerComponent
from scheduler.core.components.nighteventsmanager import NightEventsManager
from scheduler.core.plans import Plans, Visit
from scheduler.core.programprovider.abstract import ProgramProvider
from scheduler.core.sources.sources import Sources
from scheduler.services import logger_factory
from scheduler.services.resource import NightConfiguration
from scheduler.services.resource import ResourceService
from scheduler.services.sight.calculator.calculator import Calculator
from scheduler.services.sight.calculator.constants import SITE_KEY_TO_ID
from scheduler.services.sight.calculator.models import ObservationRequest
from scheduler.services.sight.database.connection import run_db_sync, session_scope
from scheduler.services.telemetry import timed
from scheduler.services.telemetry.perf import record_sight_fallback, timed_function
from scheduler.services.sight.calculations.night_events import calculate_night_events_for_night
from scheduler.services.sight.calculations.stage1 import calculate_stage1
from scheduler.services.sight.calculations.stage2 import calculate_visibility as sight_calculate_visibility
from scheduler.services.sight.calculations.arrays import unpack_array
from scheduler.services.sight._temporary.lucupy_adapters import (
    site_shim,
    target_create,
    target_shim,
    stage2_constraints,
)
from scheduler.services.sight.helpers import (
    align_to_start,
    build_target_info,
    cumulative_remaining_by_night,
    resize_to,
)

__all__ = [
    'Collector',
]

from scheduler.time_accountant.time_accountant import TimeAccountant

_logger = logger_factory.create_logger(__name__)


def _obs_to_request(obs: Observation, program: Optional[Program], range_end: datetime) -> ObservationRequest:
    """Build a Sight ObservationRequest from a lucupy Observation.

    Sight applies the constraints only to an observation it has no stored row for and
    calculates on the spot, so they must match the ones the aggregator stores rows with.
    """
    base = obs.base_target()
    return ObservationRequest(
        observation_id=obs.id.id,
        target_name=base.name if base is not None else '',
        site_id=obs.site.name,
        constraints=stage2_constraints(
            obs,
            # The night configuration filter already dropped observations missing resources.
            has_resources=True,
            can_schedule=True,
            range_end=range_end,
            program_start=program.start if program is not None else None,
            program_end=program.end if program is not None else None,
        ),
    )


# TODO: Merge this if possible with Visit.
# TODO: This is just used internally to the Collector and thus we do not export it outside of this package.
@final
@dataclass(frozen=True)
class GroupVisits:
    """Container for holding group information for each visit"""

    group: Group
    visits: List[Visit]

    def start_time_slot(self):
        if not self.visits:
            raise RuntimeError(f'start_time_slot requested, but no visits recorded for {self.group.unique_id}')
        # return min([v.start_time_slot for v in self.visits])
        return self.visits[0].start_time_slot

    def end_time_slot(self):
        if not self.visits:
            raise RuntimeError(f'end_time_slot requested, but no visits recorder for {self.group.unique_id}')
        return self.visits[-1].start_time_slot + self.visits[-1].time_slots - 1


@final
@dataclass
class Collector(SchedulerComponent):
    """
    The interval [start_vis_time, end_vis_time] indicates the time interval that we want to consider during
    the scheduling for visibility time. Note that the generation of plans will begin on the night indicated by
    start_vis_time and proceed for num_nights_to_schedule, a parameter passed to the Selector, which must
    represent fewer nights than in the [start_vis_time, end_vis_time] schedule.

    Also note that we never have need to calculate visibility retroactively, hence why plan generation begins
    on the night of start_vis_time.

    Here, we just perform the necessary calculations, and are not concerned with the number of nights to be
    scheduled.
    """

    start_vis_time: datetime
    end_vis_time: datetime
    num_of_nights: int
    sites: FrozenSet[Site]
    semesters: FrozenSet[Semester]
    night_times: Dict[Site, Tuple[Time, Time]]
    sources: Sources
    time_slot_length: TimeDelta
    program_types: FrozenSet[ProgramTypes]
    obs_classes: FrozenSet[ObservationClass]
    defer_night_events: bool = False  # If True, skip night_events initialization in __post_init__

    # Visibility-loading override.
    use_local_visibility: Optional[bool] = None

    # Per-instance per-night visibility map populated by _load_visibility_from_sight.
    # Each Collector owns its own copy — never make this a ClassVar (would break
    # concurrent sims by sharing state across instances).
    _visible_obs_by_night: Dict[NightIndex, set[ObservationID]] = field(default_factory=dict)

    # The programs as read in.
    _programs: Dict[ProgramID, Program] = field(default_factory=dict, init=False)

    # A set of ObservationIDs per ProgramID.
    _observations_per_program: Dict[ProgramID, FrozenSet[ObservationID]] = field(default_factory=dict, init=False)

    # This is a map of observation information that is computed as the programs
    # are read in. It contains both the Observation and the base Target (if any) for
    # the observation.
    _observations: Dict[ObservationID, Tuple[Observation, Optional[Target]]] = field(default_factory=dict, init=False)

    # The observations apply_ignored_observations set inactive, so un-ignoring one restores only
    # what was flipped here and never reactivates an observation that came in inactive.
    _ignored_obs_ids: set[ObservationID] = field(default_factory=set, init=False)

    # The target information is dependent on the:
    # 1. TargetName
    # 2. ObservationID (for the associated constraints and site)
    # 4. NightIndex of interest
    # We want the ObservationID in here so that any target sharing in GPP is deliberately split here, since
    # the target info is observation-specific due to the constraints and site.
    _target_info: TargetInfoMap = field(default_factory=dict, init=False)

    # Manage the NightEvents with a NightEventsManager to avoid unnecessary recalculations.
    # is a Singleton so it can be a ClassVar as is shared for all classes. State is not hold here
    _night_events_manager: ClassVar[NightEventsManager] = NightEventsManager()

    # TODO: This will be moved out when event processing is handled.
    _resource_service: ResourceService = field(default=None, init=False)

    # The default timeslot length currently used.
    DEFAULT_TIMESLOT_LENGTH: ClassVar[Time] = 1.0 * u.min

    # These are exclusive to the create_time_array.
    _MIN_NIGHT_EVENT_TIME: ClassVar[Time] = Time('1980-01-01 00:00:00', format='iso', scale='utc')

    # NOTE: This logs an ErfaWarning about dubious year. This is due to using a future date and not knowing
    # how many leap seconds have happened: https://github.com/astropy/astropy/issues/5809
    _MAX_NIGHT_EVENT_TIME: ClassVar[Time] = Time('2100-01-01 00:00:00', format='iso', scale='utc')

    # Decide whether to use Redis.
    with_redis: ClassVar[bool] = config.collector.with_redis

    def __post_init__(self):
        """
        Initializes the internal data structures for the Collector and populates them.
        """
        # Check that the times are valid.
        if not isinstance(self.start_vis_time, datetime):
            msg = f'Illegal start time (must be datetime): {self.start_vis_time}.'
            raise ValueError(msg)
        if not isinstance(self.end_vis_time, datetime):
            msg = f'Illegal end time (must be datetime): {self.end_vis_time}.'
            raise ValueError(msg)
        if self.start_vis_time > self.end_vis_time:
            msg = f'Start time ({self.start_vis_time}) cannot occur later than end time ({self.end_vis_time}).'
            raise ValueError(msg)

        # Set up the time grid for the period under consideration in calculations: this is an astropy Time
        # object from start_time to end_time inclusive, with one entry per day.
        # Note that the format is in jdate.
        self.time_grid = Time(
            np.arange(self.start_vis_time, self.end_vis_time + timedelta(days=1.0), timedelta(days=1.0))
        )

        # The number of nights for which we are performing calculations.
        self.num_nights_calculated = len(self.time_grid)
        # print(f"Collector: time_grid start/end {self.time_grid[0]} {self.time_grid[-1]} {self.num_nights_calculated}")

        # TODO: This code can be greatly simplified. The night_events only have to be calculated once.
        # Create the night events, which contain the data for all given nights by site.
        # This may retrigger a calculation of the night events for one or more sites.
        # Only initialize if not deferred (for async initialization later)
        if not self.defer_night_events:
            night_start_time = None
            night_end_time = None
            self.night_events = {
                site: Collector._night_events_manager.get_night_events(
                    self.time_grid, night_start_time, night_end_time, self.time_slot_length, site
                )
                for site in self.sites
            }
        self._resource_service = self.sources.origin.resource

        self.time_accountant = TimeAccountant(self.sites, list(map(lambda x: NightIndex(x), range(self.num_of_nights))))

    async def async_init_night_events(self):
        """
        Initialize night_events asynchronously using asyncio.to_thread to avoid blocking.
        This should be called after construction when defer_night_events=True.
        """
        if hasattr(self, 'night_events'):
            _logger.warning("night_events already initialized, skipping async initialization")
            return

        # Initialize night_events dict
        self.night_events = {}

        # Initialize night events for each site asynchronously
        for site in self.sites:
            night_start_time, night_end_time = (self.night_times or {}).get(site, (None, None))

            self.night_events[site] = await asyncio.to_thread(
                Collector._night_events_manager.get_night_events,
                self.time_grid,
                night_start_time,
                night_end_time,
                self.time_slot_length,
                site,
            )
        _logger.info("Night events initialized asynchronously")

    def get_night_length(self, site: Site, night_index: NightIndex) -> TimeDelta:
        night_start = self.night_events[site].times[night_index][0]
        night_end = self.night_events[site].times[night_index][-1]
        utc_night_start = night_start.utc.to_datetime(timezone=timezone.utc)
        utc_night_end = night_end.utc.to_datetime(timezone=timezone.utc)
        return utc_night_start, utc_night_end

    def get_twilights(self, site: Site, night_index: NightIndex) -> Tuple[datetime, datetime]:
        """
        The evening and morning 12° twilights, in UTC.

        Unlike get_night_length, these do not move with a custom start or end of night.
        """
        night_events = self.night_events[site]
        eve_twilight = night_events.twilight_evening_12[night_index].utc.to_datetime(timezone=timezone.utc)
        morn_twilight = night_events.twilight_morning_12[night_index].utc.to_datetime(timezone=timezone.utc)
        return eve_twilight, morn_twilight

    def get_custom_night_times(
        self, site: Site, night_index: NightIndex
    ) -> Tuple[Optional[datetime], Optional[datetime]]:
        """
        The custom start and end of night, in UTC, or None where the night runs to the twilight.

        Only the first night of the time grid is shortened by them.
        """
        night_events = self.night_events[site]
        if night_index != 0:
            return None, None
        return tuple(
            None if t is None else t.utc.to_datetime(timezone=timezone.utc)
            for t in (night_events.night_start_time, night_events.night_end_time)
        )

    def get_night_events(self, site: Site) -> NightEvents:

        night_start_time = None
        night_end_time = None
        if site in self.night_times:
            night_start_time = self.night_times[site][0]
            night_end_time = self.night_times[site][1]

        return Collector._night_events_manager.get_night_events(
            self.time_grid, night_start_time, night_end_time, self.time_slot_length, site
        )

    def get_program_ids(self) -> Iterable[ProgramID]:
        """
        Return a list of all the program IDs stored in the Collector.
        """
        return self._programs.keys()

    def get_program(self, program_id: ProgramID) -> Optional[Program]:
        """
        If a program with the given ID exists, return it.
        Otherwise, return None.
        """
        return self._programs.get(program_id, None)

    def apply_ignored_observations(self, ignored: FrozenSet[str]) -> None:
        """
        Set inactive the observations the operators chose to ignore, so the Selector passes over them.

        Args:
            ignored: observation labels, or program labels to ignore all of a program's observations.
        """
        for program_id, program in self._programs.items():
            program_ignored = program_id.id in ignored
            for obs in program.observations():
                if program_ignored or obs.id.id in ignored:
                    if obs.active:
                        obs.active = False
                        self._ignored_obs_ids.add(obs.id)
                elif obs.id in self._ignored_obs_ids:
                    obs.active = True
                    self._ignored_obs_ids.discard(obs.id)
        if self._ignored_obs_ids:
            _logger.info(f'Ignoring observations: {sorted(o.id for o in self._ignored_obs_ids)}.')

    def get_all_observations(self) -> Iterable[Observation]:
        return [obs_data[0] for obs_data in self._observations.values()]

    def get_observation_ids(self, program_id: Optional[ProgramID] = None) -> Optional[Iterable[ObservationID]]:
        """
        Return the observation IDs in the Collector.
        If the prog_id is specified, limit these to those in the specified in the program.
        If no such prog_id exists, return None.
        If no prog_id is specified, return a complete list of observation IDs.
        """
        if program_id is None:
            return self._observations.keys()
        return self._observations_per_program.get(program_id, None)

    def get_observation(self, obs_id: ObservationID) -> Optional[Observation]:
        """
        Given an ObservationID, if it exists, return the Observation.
        If not, return None.
        """
        value = self._observations.get(obs_id, None)
        return None if value is None else value[0]

    def get_base_target(self, obs_id: ObservationID) -> Optional[Target]:
        """
        Given an ObservationID, if it exists and has a base target, return the Target.
        If one of the conditions is not met, return None.
        """
        value = self._observations.get(obs_id, None)
        return None if value is None else value[1]

    def get_observation_and_base_target(self, obs_id: ObservationID) -> Optional[Tuple[Observation, Optional[Target]]]:
        """
        Given an ObservationID, if it exists, return the Observation and its Target.
        If not, return None.
        """
        return self._observations.get(obs_id, None)

    def get_target_info(self, obs_id: ObservationID) -> Optional[TargetInfoNightIndexMap]:
        """
        Given an ObservationID, if the observation exists and there is a target for the
        observation, return the target information as a map from NightIndex to TargetInfo.
        """
        info = self.get_observation_and_base_target(obs_id)
        if info is None:
            return None

        obs, target = info
        if target is None:
            return None

        target_name = target.name
        return self._target_info.get((target_name, obs_id), None)

    def load_programs(self, program_provider_class: Type[ProgramProvider], data: Iterable[dict]) -> None:
        """
        Load the programs provided as JSON or GPP disctionaries into the Collector.

        The program_provider should be a concrete implementation of the API to read in
        programs.

        The json_data comprises the program inputs as an iterable object per site. We use iterable
        since the amount of data here might be enormous, and we do not want to store it all
        in memory at once.

        In an OCS Program, all observations are guaranteed to be at the same site;
        however, since this may not always be the case and will not in GPP, we still process all programs
        and simply omit observations that are not at a site listed in the desired sites.
        """
        if not (isclass(program_provider_class) and issubclass(program_provider_class, ProgramProvider)):
            raise ValueError('Collector load_programs requires a ProgramProvider class as the second argument')
        program_provider = program_provider_class(self.obs_classes, self.sources)

        # Purge the old programs and observations.
        self._programs = {}
        self._observations = {}
        self._observations_per_program = {}
        self._target_info = {}
        self._visible_obs_by_night = {}

        # Keep a list of the observations for parallel processing.
        parsed_observations: List[Tuple[ProgramID, Observation]] = []

        # Read in the programs.
        # Count the number of parse failures.
        bad_program_count = 0

        # Night configurations
        nc = {}
        for site in self.sites:
            nc[site] = self.night_configurations(site, np.arange(self.num_nights_calculated))

        for next_program in data:
            try:
                if len(next_program.keys()) == 1:
                    # Extract the data from the OCS JSON program. We do not need the top label.
                    next_data = next(iter(next_program.values()))
                else:
                    # This is a dictionary from GPP
                    next_data = next_program

                # Check if id is already in programs, otherwise add new program
                # program_id = program_provider.get_program_id(next_data)  # TODO: get the ID from the program provider
                program = program_provider.parse_program(next_data)

                # If program could not be parsed, skip. This happens in one of three cases:
                # 1. Program semester cannot be determined from ID.
                # 2. Program type cannot be determined from ID.
                # 3. Program root group is empty.
                if program is None:
                    _logger.debug(f'Program {next_data["id"]} fails parsing')
                    continue

                # TODO: improve this. Pass the semesters into the program_provider and return None as soon
                # TODO: as we know that the program is not from a semester in which we are interested.
                # If program semester is not in the list of specified semesters, skip.
                # Don't restrict by semester, programs often are active in other semesters
                # if program.semester is None or program.semester not in self.semesters:
                #     _logger.debug(f'Program {program.id} has semester {program.semester} (not included, skipping).')
                #     continue

                # If a program has no time awarded, then we will get a divide by zero in scoring, so skip it.
                if program.program_awarded() == ZeroTime:
                    _logger.debug(f'Program {program.id} has awarded time of zero (skipping).')
                    continue

                # If a program ID is repeated, warn and overwrite.
                if program.id in self._programs.keys():
                    _logger.warning(f'Data contains a repeated program with id {program.id} (overwriting).')

                self._programs[program.id] = program

                # Set the observation IDs for this program.
                # We only want the observations that are located at the sites supported by the collector.
                # TODO: In GPP, if an AndGroup exists where the observations are not all from the same site, then
                # TODO: this should be an error.
                # TODO: In the case of an OrGroup, we only want:
                # TODO: 1. The branches that are OrGroups and are nonempty (i.e. have obs).
                # TODO: 2. The branches that are AndGroups and are nonempty (i.e. all obs are from the same site).
                # TODO: Applying this logic recursively should ensure only Groups that can be completed are included.
                site_supported_obs = [obs for obs in program.observations() if obs.site in self.sites]
                if site_supported_obs:
                    self._observations_per_program[program.id] = frozenset(obs.id for obs in site_supported_obs)
                    parsed_observations.extend((program.id, obs) for obs in site_supported_obs)

            except Exception as e:
                bad_program_count += 1
                _logger.warning(f'Could not parse program: {e}')

        if bad_program_count:
            _logger.error(f'Could not parse {bad_program_count} programs.')

        obs_with_resources: dict[NightIndex, list[Observation]] = {}
        # First filter: is the observation instrument available or according to the program calendar?

        for n_idx in range(self.num_nights_calculated):
            night_idx = NightIndex(n_idx)
            obs_with_resources.setdefault(night_idx, [])
            for p_id, obs in parsed_observations:
                if "GMOS" in obs.instrument().id:
                    has_resources = all(
                        [resource in nc[obs.site][night_idx].resources for resource in obs.required_resources()]
                    )
                else:
                    has_resources = all(
                        [
                            resource in nc[obs.site][night_idx].resources
                            for resource in obs.required_resources()
                            if resource.type != ResourceType.FILTER
                            and resource.type != ResourceType.DISPERSER
                            and resource.type != ResourceType.FPU
                        ]
                    )

                if not has_resources:
                    continue

                # Is the program excluded on a given night due to block scheduling
                # A rapid ToO can be triggered on any night, including one where its program is
                # blocked, so block scheduling must not drop it from the visibility calculation:
                # without TargetInfo the Selector cannot schedule it once it is activated. The
                # Selector re-applies the night filter, and the rapid override, per night.
                prog = self.get_program(p_id)
                can_schedule = obs.too_type is TooType.RAPID or nc[obs.site][night_idx].filter.program_filter(prog)
                if not can_schedule:
                    continue

                obs_with_resources[night_idx].append(obs)

        if self._use_local_visibility():
            # In-memory compute, no DB. Same code path async_load_programs uses.
            self._compute_visibility_locally(parsed_observations, obs_with_resources)
        else:
            try:
                self._load_visibility_from_sight(obs_with_resources)
            except Exception as exc:
                record_sight_fallback()
                _logger.warning(f'Sight visibility load failed ({exc}); falling back to local computation.')
                self._compute_visibility_locally(parsed_observations, obs_with_resources)
        for _p_id, _obs in parsed_observations:
            base = _obs.base_target()
            self._observations[_obs.id] = _obs, base

        _logger.info(f'Collected {len(self._observations)} observations: {[o.id for o in self._observations.keys()]}.')

    def get_visible_observations_for_night(self, night_idx: NightIndex) -> set[ObservationID]:
        return self._visible_obs_by_night.get(night_idx, set())

    def get_visible_nights_for_observation(self, obs_id: ObservationID) -> set[NightIndex]:
        return {n for n, ids in self._visible_obs_by_night.items() if obs_id in ids}

    def _use_local_visibility(self) -> bool:
        """Resolve whether to compute visibility in-process vs. read from sight.

        An explicit ``use_local_visibility`` (True/False) wins; otherwise defer to
        the global ``collector.visibility_strategy`` config ('local' -> True,
        anything else, e.g. 'sight' -> False).
        """
        if self.use_local_visibility is not None:
            return self.use_local_visibility
        return str(config.collector.visibility_strategy).strip().lower() == 'local'

    def _parse_programs(
        self, program_provider: ProgramProvider, data: Iterable[dict]
    ) -> Tuple[List[Tuple[ProgramID, Observation]], int]:
        """
        Parse the fetched program payloads into this Collector's program tables.

        Returns:
            The (program_id, observation) pairs for the requested sites, and the number of
            programs that failed to parse.
        """
        parsed_observations: List[Tuple[ProgramID, Observation]] = []
        bad_program_count = 0

        for next_program in data:
            try:
                if len(next_program.keys()) == 1:
                    next_data = next(iter(next_program.values()))
                else:
                    next_data = next_program

                program = program_provider.parse_program(next_data)
                if program is None:
                    continue

                # if program.semester is None or program.semester not in self.semesters:
                #    _logger.debug(f'Program {program.id} has semester {program.semester} (not included, skipping).')
                #    continue

                if program.program_awarded() == ZeroTime:
                    _logger.debug(f'Program {program.id} has awarded time of zero (skipping).')
                    continue

                if program.id in self._programs.keys():
                    _logger.warning(f'Data contains a repeated program with id {program.id} (overwriting).')

                self._programs[program.id] = program

                site_supported_obs = [obs for obs in program.observations() if obs.site in self.sites]
                if site_supported_obs:
                    self._observations_per_program[program.id] = frozenset(obs.id for obs in site_supported_obs)
                    parsed_observations.extend((program.id, obs) for obs in site_supported_obs)

            except Exception as e:
                bad_program_count += 1
                _logger.warning(f'Could not parse program: {e}')

        return parsed_observations, bad_program_count

    def _filter_by_night_configuration(
        self,
        parsed_observations: List[Tuple[ProgramID, Observation]],
        nc: Dict[Site, Dict[NightIndex, NightConfiguration]],
    ) -> Dict[NightIndex, List[Observation]]:
        """
        Drop the observations a night cannot run: missing resources, or blocked by the
        program calendar filter.

        Only the scheduled nights (the first `num_of_nights`) are checked against every
        observation. The remaining nights of the visibility period only feed the remaining
        visibility of the observations that can be scheduled, so they are checked against
        that subset alone. This keeps the expensive visibility calculation from running
        over the whole period for observations that will never be scored.
        """
        scheduled_nights, remaining_nights = self._split_nights()
        obs_with_resources = self._filter_nights(parsed_observations, nc, scheduled_nights)

        schedulable_ids = {obs.id for night_obs in obs_with_resources.values() for obs in night_obs}
        candidates = self._carry_into_remaining_nights(parsed_observations, schedulable_ids, 'schedulable')
        obs_with_resources.update(self._filter_nights(candidates, nc, remaining_nights))
        return obs_with_resources

    def _split_nights(self) -> Tuple[range, range]:
        """
        The nights being scheduled, and the remaining nights of the visibility period, which
        only feed the remaining visibility fraction of the scheduled observations.
        """
        num_scheduled = min(self.num_of_nights, self.num_nights_calculated)
        return range(num_scheduled), range(num_scheduled, self.num_nights_calculated)

    def _carry_into_remaining_nights(
        self, parsed_observations: List[Tuple[ProgramID, Observation]], kept_ids: set, reason: str
    ) -> List[Tuple[ProgramID, Observation]]:
        """
        The observations in `kept_ids`, the only ones whose remaining nights are worth computing.
        """
        candidates = [(p_id, obs) for p_id, obs in parsed_observations if obs.id in kept_ids]
        _, remaining_nights = self._split_nights()
        if remaining_nights:
            _logger.info(
                f'Remaining nights {remaining_nights.start}-{remaining_nights.stop - 1} limited to the '
                f'{len(candidates)}/{len(parsed_observations)} observations {reason} in the scheduled nights.'
            )
        return candidates

    def _filter_nights(
        self,
        observations: List[Tuple[ProgramID, Observation]],
        nc: Dict[Site, Dict[NightIndex, NightConfiguration]],
        nights: range,
    ) -> Dict[NightIndex, List[Observation]]:
        """
        Apply the night configuration filter to `observations` for each night in `nights`.
        """
        return {NightIndex(n_idx): self._filter_night(NightIndex(n_idx), observations, nc) for n_idx in nights}

    def _filter_night(
        self,
        night_idx: NightIndex,
        observations: List[Tuple[ProgramID, Observation]],
        nc: Dict[Site, Dict[NightIndex, NightConfiguration]],
    ) -> List[Observation]:
        """
        The observations in `observations` that can run on night `night_idx`.
        """
        night_obs: List[Observation] = []
        dropped_resources = 0
        dropped_by_filter = 0
        missing_resources = set()
        for p_id, obs in observations:
            night_resources = nc[obs.site][night_idx].resources
            if "GMOS" in obs.instrument().id:
                required = list(obs.required_resources())
            else:
                required = [
                    resource
                    for resource in obs.required_resources()
                    if resource.type != ResourceType.FILTER
                    and resource.type != ResourceType.DISPERSER
                    and resource.type != ResourceType.FPU
                ]
            missing = [r for r in required if r not in night_resources]
            if missing:
                dropped_resources += 1
                missing_resources.update(r.id for r in missing)
                continue
            # Rapid ToOs bypass block scheduling here so that they always have visibility
            # data available for activation. See the note in load_programs.
            if obs.too_type is not TooType.RAPID and not nc[obs.site][night_idx].filter.program_filter(
                self.get_program(p_id)
            ):
                dropped_by_filter += 1
                continue
            night_obs.append(obs)

        _logger.info(
            f'Night configuration filter night={int(night_idx)}: '
            f'{len(night_obs)}/{len(observations)} schedulable '
            f'({dropped_resources} missing resources, {dropped_by_filter} blocked by program filter)'
            + (f'; resources not available: {sorted(missing_resources)}' if missing_resources else '')
        )
        return night_obs

    async def async_load_programs(self, program_provider_class: Type[ProgramProvider], data: Iterable[dict]) -> None:
        _logger.info("Starting async_load_programs...")

        if not (isclass(program_provider_class) and issubclass(program_provider_class, ProgramProvider)):
            raise ValueError('Collector load_programs requires a ProgramProvider class as the second argument')
        program_provider = program_provider_class(self.obs_classes, self.sources)
        _logger.debug("Program provider created")

        # Night configurations - run in thread to avoid blocking
        _logger.debug("Loading night configurations...")
        nc = {}
        for site in self.sites:
            nc[site] = await asyncio.to_thread(self.night_configurations, site, np.arange(self.num_nights_calculated))

            _logger.info(
                f'Night configurations for {site.name}: '
                + ', '.join(
                    f'night={int(n_idx)} local_date={c.local_date} '
                    f'resources={len(c.resources)} lgs={c.is_lgs} too={c.too_status}'
                    for n_idx, c in nc[site].items()
                )
            )

        # Parsing is CPU bound so we use a thread
        parsed_observations, bad_program_count = await asyncio.to_thread(self._parse_programs, program_provider, data)

        if not parsed_observations:
            raise Exception('No observations found after parsing programs.')

        if bad_program_count:
            _logger.error(f'Could not parse {bad_program_count} programs.')

        # Off the loop as well as local visibility calculations/Horizons calls might be extensive.
        if self._use_local_visibility():
            await self._async_load_visibility_locally(parsed_observations, nc)
        else:
            try:
                # Applies the night configuration filter itself, between the Sight queries.
                await self._async_load_visibility_from_sight(parsed_observations, nc)
            except Exception as exc:
                record_sight_fallback()
                _logger.warning(f'Sight visibility load failed ({exc}); falling back to local computation.')
                await self._async_load_visibility_locally(parsed_observations, nc)

        for _p_id, _obs in parsed_observations:
            self._observations[_obs.id] = _obs, _obs.base_target()

        _logger.info(f'Collected {len(self._observations)} observations: {[o.id for o in self._observations.keys()]}.')

    def night_configurations(self, site: Site, night_indices: NightIndices) -> Dict[NightIndices, NightConfiguration]:
        """
        Return the list of NightConfiguration for the site and nights under configuration.
        """
        return {
            night_idx: self._resource_service.get_night_configuration(
                site, self.get_night_events(site).time_grid[night_idx].datetime.date() - Day
            )
            for night_idx in night_indices
        }

    def _get_group(self, obs: Observation) -> Group:
        """Return the group that an observation is a member of."""
        # TODO: How do we handle nested scheduling groups? Right now, if in a subgroup of a scheduling group, will fail.
        program = self.get_program(obs.belongs_to)

        # Look for obs in the specified group. Compare by ID to avoid comparing full objects.
        def find_obs(g: Group) -> bool:
            return any(obs.unique_id == group_obs.unique_id for group_obs in g.observations())

        for group in program.root_group.children:
            if group.is_scheduling_group():
                for subgroup in group.children:
                    if find_obs(subgroup):
                        return group
            else:
                if find_obs(group):
                    return group

        # This should never happen: cannot find observation in program.
        raise RuntimeError(f'Could not find observation {obs.id.id} in program {program.id.id}.')

    def accounting_snapshot(self, plans: Plans, site: Site) -> Callable[[], None]:
        """
        Save what time_accounting(plans, {site}) can change, to undo it: the function returned
        puts it back as it is now.

        That is, for every observation in a group the site's plan visits: its status and the
        time accounting fields of its atoms, and its time accountant records for the plans'
        night; the number observed of each of those groups; and each visit's completion.
        Keep this in step with time_accounting.
        """
        visits = [visit for plan in plans if plan.site == site for visit in plan.visits]
        groups = {}
        for visit in visits:
            group = self._get_group(self.get_observation(visit.observation.id))
            groups[group.unique_id] = group
        observations = {obs.id: obs for group in groups.values() for obs in group.observations()}

        saved_visits = [(visit, visit.completion) for visit in visits]
        saved_groups = [(group, group.number_observed) for group in groups.values()]
        saved_observations = [
            (obs, obs.status, [dict(vars(atom)) for atom in obs.sequence]) for obs in observations.values()
        ]
        saved_records = self.time_accountant.snapshot_records(site, plans.night_idx, observations)

        def restore() -> None:
            for visit, completion in saved_visits:
                visit.completion = completion
            for group, number_observed in saved_groups:
                group.number_observed = number_observed
            for obs, status, atom_values in saved_observations:
                obs.status = status
                for atom, values in zip(obs.sequence, atom_values):
                    for name, value in values.items():
                        setattr(atom, name, value)
            self.time_accountant.restore_records(site, plans.night_idx, saved_records)

        return restore

    def time_accounting(
        self,
        plans: Plans,
        sites: FrozenSet[Site] = ALL_SITES,
        end_timeslot_bounds: Optional[Dict[Site, Optional[TimeslotIndex]]] = None,
    ) -> None:
        """
        For the given plans, which contain a set of plans for all sites for one night,
        perform time accounting on the plans for the specified sites up until the specified
        end timeslot for the site.

        If the end timeslot bound occurs during a visit, charge up to that timeslot
        For now, scheduling groups are charged only if they can be done completely.

        If end_timeslot_idx is not specified or not specified for a given site,
        then we perform time accounting across the entire night.
        """
        # Avoids repeated conversions in loop.
        time_slot_length = self.time_slot_length.to_datetime()

        for plan in plans:
            if plan.site not in sites:
                continue

            self.time_accountant.set_current(plan.site, plans.night_idx)
            # Determine the end timeslot for the site if one is specified.
            # We set to None is the whole night is to be done.
            end_timeslot_bound = end_timeslot_bounds.get(plan.site) if end_timeslot_bounds is not None else None
            # print(f'time_accounting: end_timeslot_bounds {end_timeslot_bounds}, end_timeslot_bound {end_timeslot_bound}')

            grpvisits = []
            # Restore this if we actually need ii, but seems it was just being used to check that grpvisits nonempty.
            # for ii, visit in enumerate(sorted(plan.visits, key=lambda v: v.start_time_slot)):
            for visit in sorted(plan.visits, key=lambda v: v.start_time_slot):
                obs = self.get_observation(visit.observation.id)
                group = self._get_group(obs)
                # print(f'time_accounting: {obs.id.id} {group.id.id} {group.unique_id.id}')
                if grpvisits and group.is_scheduling_group() and group == grpvisits[-1].group:
                    grpvisits[-1].visits.append(visit)
                else:
                    grpvisits.append(GroupVisits(group=group, visits=[visit]))

            for grpvisit in grpvisits:
                # Determine if group should be charged
                if grpvisit.group.is_scheduling_group():
                    # For now, only charge a scheduling group if it can be done fully
                    charge_group = end_timeslot_bound is None or end_timeslot_bound > grpvisit.end_time_slot()
                else:
                    # A non-scheduling group holds exactly one visit. Measure the atom that visit
                    # will actually run: an observation resumed from an earlier night starts partway
                    # into the sequence, and its leading atoms will not be repeated. Converting once,
                    # from atom_start_idx, makes this the same expression the atom loop applies to
                    # that atom, so the gate is exactly "its first atom finished before the bound".
                    first_visit = grpvisit.visits[0]
                    observation = self.get_observation(first_visit.observation.id)
                    cumul_seq = observation.cumulative_exec_times()
                    n_slots_atom0 = time2slots(
                        time_slot_length, observation.acq_overhead + cumul_seq[first_visit.atom_start_idx]
                    )  # noqa
                    slot_atom0_end = first_visit.start_time_slot + n_slots_atom0 - 1
                    charge_group = end_timeslot_bound is None or end_timeslot_bound > slot_atom0_end

                # Charge if the end slot is less than this
                if end_timeslot_bound is not None:
                    end_timeslot_charge = end_timeslot_bound
                else:
                    end_timeslot_charge = grpvisit.end_time_slot() + 1

                # Charge to not_charged if the bound occurs during an AND (scheduling) group
                # TODO: for NIR + telluric, check if the standard was taken before the event, if so then charge for
                # what was observed and make a new copy of the telluric
                not_charged = (
                    grpvisit.group.is_scheduling_group()
                    and grpvisit.start_time_slot() <= end_timeslot_charge <= grpvisit.end_time_slot()
                )

                # prog_obs = grpvisit.group.program_observations()
                part_obs = grpvisit.group.partner_observations()

                visit_observations: Dict[ObservationID, Observation] = {}
                atoms_charged: Dict[ObservationID, int] = {}

                for visit in grpvisit.visits:
                    # Observation information
                    observation = self.get_observation(visit.observation.id)
                    visit_observations.setdefault(observation.id, observation)
                    atoms_charged.setdefault(observation.id, 0)

                    # Cumulative exec_times of unobserved atoms
                    cumul_seq = observation.cumulative_exec_times()
                    obs_seq = observation.sequence

                    # Loop over atoms
                    for atom_idx in range(visit.atom_start_idx, visit.atom_end_idx + 1):
                        # Slots from the start of the visit through this atom.
                        # These boundaries are the ones GreedyMax._length_visit used to size the visit.
                        slot_length_visit = time2slots(time_slot_length, observation.acq_overhead + cumul_seq[atom_idx])  # noqa
                        slot_atom_end = visit.start_time_slot + slot_length_visit - 1

                        if atom_idx == visit.atom_start_idx:
                            slot_atom_length = slot_length_visit
                        else:
                            prev_slot_length_visit = time2slots(
                                time_slot_length, observation.acq_overhead + cumul_seq[atom_idx - 1]
                            )  # noqa
                            slot_atom_length = slot_length_visit - prev_slot_length_visit
                        if slot_atom_length > 0:
                            slot_atom_start = slot_atom_end - slot_atom_length + 1
                        else:
                            slot_atom_start = slot_atom_end - slot_atom_length

                        if slot_atom_end < end_timeslot_charge:
                            if charge_group:
                                # Charge to program or partner
                                atom_record = self.time_accountant.get_record(observation, obs_seq[atom_idx])

                                obs_seq[atom_idx].program_used = obs_seq[atom_idx].prog_time
                                obs_seq[atom_idx].partner_used = obs_seq[atom_idx].part_time

                                atom_record.program_used = atom_record.prog_time
                                atom_record.partner_used = atom_record.part_time

                                # Charge acquisition to the first atom.
                                if atom_idx == visit.atom_start_idx:
                                    if observation.obs_class == ObservationClass.PARTNERCAL:
                                        obs_seq[atom_idx].partner_used += observation.acq_overhead
                                        atom_record.partner_used += observation.acq_overhead
                                    elif (
                                        observation.obs_class == ObservationClass.SCIENCE
                                        or observation.obs_class == ObservationClass.PROGCAL
                                    ):
                                        obs_seq[atom_idx].program_used += observation.acq_overhead
                                        atom_record.program_used += observation.acq_overhead

                                obs_seq[atom_idx].observed = True
                                obs_seq[atom_idx].qa_state = QAState.PASS

                                atom_record.observed = True
                                atoms_charged[observation.id] += 1

                            elif not_charged:
                                # charge to not_charged
                                atom_record = self.time_accountant.get_record(observation, obs_seq[atom_idx])

                                not_charged_time = (
                                    end_timeslot_charge - slot_atom_start + 1
                                ) * self.time_slot_length.to_datetime()
                                obs_seq[atom_idx].not_charged += not_charged_time
                                atom_record.not_charged += not_charged_time

                    visit.completion = f'{sum(1 for atom in obs_seq if atom.observed)}/{len(obs_seq)}'

                if charge_group:
                    # Set the status from what was executed, not from what was planned. An
                    # observation with any atom left unobserved must not be marked OBSERVED:
                    # the Selector skips OBSERVED observations, so doing would strand its
                    # remaining atoms for the rest of the run.
                    for observation in visit_observations.values():
                        if atoms_charged[observation.id] == 0:
                            # The bound fell before any atom of this visit could finish, so
                            # nothing was executed and the status is not ours to change.
                            _logger.debug(
                                f'No atoms charged for {observation.id.id}: leaving status {observation.status.name}.'
                            )
                        elif all(atom.observed for atom in observation.sequence):
                            _logger.debug(f'Marking observation complete: {observation.id.id}')
                            if observation.status != ObservationStatus.OBSERVED:
                                grpvisit.group.number_observed += 1
                            observation.status = ObservationStatus.OBSERVED
                            if observation in part_obs:
                                part_obs.remove(observation)
                        else:
                            _logger.debug(f'Marking observation ongoing: {observation.id.id}')
                            observation.status = ObservationStatus.ONGOING

                    # Set remaining partner cals to INACTIVE
                    for obs in part_obs:
                        _logger.debug(f'\tTime_accounting setting {obs.unique_id.id} to INACTIVE.')
                        obs.status = ObservationStatus.INACTIVE

                # Evaluate tree here?

    def _sight_date_args(self) -> tuple:
        """(start_date, end_date, site_ids) args shared by the sight loaders."""
        return (
            self.start_vis_time.date(),
            self.end_vis_time.date(),
            sorted({s.name for s in self.sites}),
        )

    def _planned_nights(self) -> frozenset[NightIndex]:
        """Nights the Selector plans: 0 .. num_of_nights - 1."""
        return frozenset(NightIndex(i) for i in range(self.num_of_nights))

    def _load_visibility_from_sight(
        self,
        filtered_observations: dict[NightIndex, list[Observation]],
    ) -> None:
        """Load visibility data from the Sight service (sync entry point).

        Bridges to the async Calculator via ``run_db_sync`` so it composes with
        the synchronous ``load_programs`` pipeline. The async pipeline must use
        ``_async_load_visibility_from_sight`` instead (no nested event loop).
        """
        per_night = run_db_sync(self._fetch_sight_data(filtered_observations, *self._sight_date_args()))
        self._apply_sight_visibility(filtered_observations, per_night)

    async def _async_load_visibility_locally(
        self,
        parsed_observations: List[Tuple[ProgramID, Observation]],
        nc: Dict[Site, Dict[NightIndex, NightConfiguration]],
    ) -> None:
        """Filter by night configuration, then compute the visibility in memory, all off the loop."""
        # Nights x observations, each doing resource set lookups.
        obs_with_resources = await asyncio.to_thread(self._filter_by_night_configuration, parsed_observations, nc)
        await asyncio.to_thread(self._compute_visibility_locally, parsed_observations, obs_with_resources)

    async def _async_load_visibility_from_sight(
        self,
        parsed_observations: List[Tuple[ProgramID, Observation]],
        nc: Dict[Site, Dict[NightIndex, NightConfiguration]],
    ) -> None:
        """Async entry point: await the Sight fetch (no ``asyncio.run``) then
        build the per-night ``TargetInfo`` exactly like the sync path.

        """
        filtered_observations, per_night = await self._fetch_sight_data_for_scheduled_nights(
            parsed_observations, nc, *self._sight_date_args()
        )
        await asyncio.to_thread(self._apply_sight_visibility, filtered_observations, per_night)

    @timed_function('collector.sight_apply')
    def _apply_sight_visibility(
        self,
        filtered_observations: dict[NightIndex, list[Observation]],
        per_night: dict,
    ) -> None:
        """Build per-night ``TargetInfo`` from fetched Sight data.

        Shared by the sync and async sight loaders. Calculator queries already
        ran (results in ``per_night``); this is pure CPU post-processing.
        """
        # Publish per-night visible observations for downstream consumers.
        # Wrap str ids back into ObservationID to match the public getter signature.
        self._visible_obs_by_night = {
            night_index: {ObservationID(obs_id) for obs_id in visible_obs_ids}
            for night_index, (visible_obs_ids, _stage1, _cumulative, _ranges) in per_night.items()
        }

        planned_nights = self._planned_nights()
        # Scheduler-grid start minus Sight night start, in slots, per (site, night).
        start_offsets: dict[tuple, int] = {}
        for night_index, observations in filtered_observations.items():
            visible_obs_ids, stage1, cumulative, ranges_by_obs = per_night[night_index]
            visible_observations = [o for o in observations if o.id.id in visible_obs_ids]
            _logger.info(
                f'Visibility filter night={int(night_index)}: {len(visible_observations)}/{len(observations)} visible.'
            )

            for obs in visible_observations:
                base = obs.base_target()
                if base is None:
                    _logger.error(f'Could not find base target for {obs.id.id}.')
                    continue

                if night_index not in planned_nights:
                    self._target_info.setdefault((base.name, obs.id), {})
                    self._observations[obs.id] = obs, base
                    continue

                rem_minutes = cumulative.get(obs.id.id, 0)
                if rem_minutes > 0:
                    rem_visibility_frac = (obs.exec_time() - obs.total_used()).total_seconds() / (rem_minutes * 60)
                else:
                    _logger.info(f'No cumulative remaining time for {obs.id} despite passing visibility filter.')
                    rem_visibility_frac = 0.0

                night_date = self.time_grid[int(night_index)].to_datetime().date()
                stage1_key = f'{obs.site.name}_{night_date.isoformat()}'
                stage1_entry = stage1.get(base.name, {}).get('nights', {}).get(stage1_key)
                if stage1_entry is None:
                    _logger.warning(f'No Stage-1 data for {base.name} at {stage1_key}; skipping {obs.id.id}.')
                    continue

                expected_length = len(self.night_events[obs.site].times[night_index])
                key = (obs.site, night_index)
                if key not in start_offsets:
                    sight_start = stage1_entry.get('night_start')
                    offset = 0
                    if sight_start is not None:
                        sched_start = self.night_events[obs.site].times[night_index][0].to_datetime(timezone.utc)
                        offset = round((sched_start - sight_start).total_seconds() / 60.0)
                    if offset != 0:
                        _logger.warning(
                            f'Sight/scheduler night-start offset of {offset} slot(s) '
                            f'at {obs.site.name} night {int(night_index)}; realigning arrays.'
                        )
                    start_offsets[key] = offset
                start_offset_slots = start_offsets[key]
                ti = build_target_info(
                    stage1_entry, rem_visibility_frac, expected_length, start_offset_slots=start_offset_slots
                )

                obs_ranges = ranges_by_obs.get(obs.id.id, [])
                if obs_ranges:
                    # Sight slot k is scheduler slot k - offset, as align_to_start shifts the arrays.
                    slot_idx = np.concatenate([np.arange(start, end + 1) for start, end in obs_ranges])
                    slot_idx = slot_idx - start_offset_slots
                    slot_idx = slot_idx[(slot_idx >= 0) & (slot_idx < expected_length)]
                    ti.visibility_slot_idx = slot_idx.astype(int)
                else:
                    ti.visibility_slot_idx = np.array([], dtype=int)

                target_info_map: TargetInfoNightIndexMap = self._target_info.setdefault((base.name, obs.id), {})
                target_info_map[night_index] = ti
                self._observations[obs.id] = obs, base

    async def _fetch_sight_data(
        self,
        filtered_observations: dict[NightIndex, list[Observation]],
        start_date,
        end_date,
        site_ids: list[str],
    ) -> dict[NightIndex, tuple[set[str], dict, dict]]:
        """Issue all required Sight Calculator queries inside one DB session."""
        async with session_scope() as session:
            calc = Calculator(session)
            await self._register_sight_targets(
                calc, (o for observations in filtered_observations.values() for o in observations), start_date, end_date
            )
            visibility = await self._query_sight_visibility(calc, filtered_observations)
            return await self._fetch_sight_stage1(
                calc, filtered_observations, visibility, start_date, end_date, site_ids
            )

    async def _fetch_sight_data_for_scheduled_nights(
        self,
        parsed_observations: List[Tuple[ProgramID, Observation]],
        nc: Dict[Site, Dict[NightIndex, NightConfiguration]],
        start_date,
        end_date,
        site_ids: list[str],
    ) -> Tuple[dict[NightIndex, list[Observation]], dict[NightIndex, tuple[set[str], dict, dict]]]:
        """Fetch Sight data for the observations that can be scheduled.

        An observation Sight finds not visible on any scheduled night is never scored, so its
        remaining nights are neither filtered nor queried, and its targets stay out of the
        Stage-1 fetch. The observations that are kept get the same remaining nights as before,
        so their remaining visibility fraction does not change. Those remaining nights only
        feed that fraction, so they are read in one range query rather than one per night.

        Returns:
            The observations filtered per night, and the per-night Sight data.
        """
        scheduled_nights, remaining_nights = self._split_nights()
        async with session_scope() as session:
            calc = Calculator(session)
            await self._register_sight_targets(calc, (o for _p, o in parsed_observations), start_date, end_date)

            filtered_observations = await asyncio.to_thread(
                self._filter_nights, parsed_observations, nc, scheduled_nights
            )
            visibility = await self._query_sight_visibility(calc, filtered_observations)

            visible_ids = {obs_id for visible_ids, _ranges, _rem in visibility.values() for obs_id in visible_ids}
            candidates = self._carry_into_remaining_nights(
                parsed_observations, {o.id for _p, o in parsed_observations if o.id.id in visible_ids}, 'visible'
            )
            remaining = await asyncio.to_thread(self._filter_nights, candidates, nc, remaining_nights)
            visibility.update(await self._query_sight_remaining_nights(calc, remaining))
            filtered_observations.update(remaining)

            per_night = await self._fetch_sight_stage1(
                calc, filtered_observations, visibility, start_date, end_date, site_ids
            )
        return filtered_observations, per_night

    async def _register_sight_targets(
        self,
        calc: Calculator,
        observations: Iterable[Observation],
        start_date,
        end_date,
    ) -> None:
        """Add to Sight the base targets of these observations that it does not have yet.

        Sight only knows the targets its aggregator registered, and leaves out as not visible
        every observation whose target it does not know (e.g. the OCS programs of a validation
        run). Each new target gets its Stage 1 data for the run's nights, and is committed at
        once so later runs over the same nights read it instead of computing it again.
        """
        payloads = {}
        for obs in observations:
            payload = target_create(obs.base_target())
            if payload is not None:
                payloads.setdefault(payload.name, payload)
        if not payloads:
            return
        known = await calc.target_repo.get_by_names(list(payloads))
        if len(known) == len(payloads):
            return
        # Another run may be registering the same targets: wait for it, then look again,
        # so they are not created twice. The lock is released by the commit below.
        await calc.target_repo.lock_registration()
        known = await calc.target_repo.get_by_names(list(payloads))
        missing = [payload for name, payload in payloads.items() if name not in known]
        if not missing:
            await calc.session.commit()
            return

        _logger.info(f'Registering {len(missing)} targets in Sight for {start_date}..{end_date}.')
        with timed('collector.sight_register_targets') as registration:
            response = await calc.create_targets_bulk(
                missing, start_date, end_date, sorted({s.name for s in self.sites})
            )
            await calc.session.commit()
        _logger.info(f'Registered {response.created}/{len(missing)} targets in Sight in {registration.elapsed:.1f}s.')
        if response.errors:
            _logger.warning(f'Sight could not register {response.failed} targets: {response.errors[:10]}')

    async def _query_sight_visibility(
        self,
        calc: Calculator,
        filtered_observations: dict[NightIndex, list[Observation]],
    ) -> dict[NightIndex, tuple[set[str], dict[str, list], dict[str, int]]]:
        """Query Sight for the observations visible on each night.

        Returns:
            Per night: the visible observation ids, their visible ranges, and their
            resource-gated remaining minutes.
        """
        visibility: dict[NightIndex, tuple[set[str], dict[str, list], dict[str, int]]] = {}
        # One request per observation across nights: expanding repeating timing windows is not free.
        requests_by_id: dict[str, ObservationRequest] = {}
        for night_index, observations in filtered_observations.items():
            if not observations:
                visibility[night_index] = set(), {}, {}
                continue
            requests = []
            for o in observations:
                if o.id.id not in requests_by_id:
                    requests_by_id[o.id.id] = _obs_to_request(o, self.get_program(o.belongs_to), self.end_vis_time)
                requests.append(requests_by_id[o.id.id])
            night_date = self.time_grid[int(night_index)].to_datetime().date()

            # Calculate visible observations for the night.
            with timed('collector.visible_observations') as visibility_query:
                visible = await calc.get_visible_observations(requests, night_date)
            _logger.info(
                f'Sight get_visible_observations night={int(night_index)} '
                f'({len(observations)} obs) took {visibility_query.elapsed:.3f}s'
            )
            visibility[night_index] = (
                {r.observation_id for r in visible},
                {r.observation_id: r.visible_ranges for r in visible},
                {r.observation_id: r.remaining_minutes for r in visible},
            )
        return visibility

    async def _query_sight_remaining_nights(
        self,
        calc: Calculator,
        filtered_observations: dict[NightIndex, list[Observation]],
    ) -> dict[NightIndex, tuple[set[str], dict[str, list], dict[str, int]]]:
        """Same result as `_query_sight_visibility` for nights after the scheduled ones,
        from one query over their whole date range.

        These nights only add their remaining minutes to the remaining visibility fraction,
        so the visible ranges are left out. An (observation, night) with no stored row goes
        through `_query_sight_visibility`, which calculates it as before.
        """
        dates = {
            night_index: self.time_grid[int(night_index)].to_datetime().date() for night_index in filtered_observations
        }
        queried = [night_index for night_index, observations in filtered_observations.items() if observations]
        stored: dict = {}
        if queried:
            obs_ids = sorted({o.id.id for night_index in queried for o in filtered_observations[night_index]})
            start, end = min(dates[n] for n in queried), max(dates[n] for n in queried)
            with timed('collector.remaining_minutes') as remaining_query:
                stored = await calc.get_remaining_minutes_in_range(obs_ids, start, end)
            _logger.info(
                f'Sight remaining minutes for {len(obs_ids)} obs over {start}..{end} '
                f'({len(stored)} stored nights) took {remaining_query.elapsed:.3f}s'
            )

        visibility: dict[NightIndex, tuple[set[str], dict[str, list], dict[str, int]]] = {}
        missing: dict[NightIndex, list[Observation]] = {}
        for night_index, observations in filtered_observations.items():
            remaining_minutes: dict[str, int] = {}
            for obs in observations:
                minutes = stored.get((obs.id.id, dates[night_index]))
                if minutes is None:
                    missing.setdefault(night_index, []).append(obs)
                elif minutes > 0:
                    remaining_minutes[obs.id.id] = minutes
            visibility[night_index] = set(remaining_minutes), {}, remaining_minutes

        if missing:
            _logger.info(
                f'{sum(len(o) for o in missing.values())} (observation, night) pairs over '
                f'{len(missing)} nights have no stored visibility; calculating them.'
            )
            for night_index, (visible_ids, _ranges, remaining_minutes) in (
                await self._query_sight_visibility(calc, missing)
            ).items():
                visibility[night_index][0].update(visible_ids)
                visibility[night_index][2].update(remaining_minutes)
        return visibility

    async def _fetch_sight_stage1(
        self,
        calc: Calculator,
        filtered_observations: dict[NightIndex, list[Observation]],
        visibility: dict[NightIndex, tuple[set[str], dict[str, list], dict[str, int]]],
        start_date,
        end_date,
        site_ids: list[str],
    ) -> dict[NightIndex, tuple[set[str], dict, dict]]:
        """Fetch Stage-1 data for the visible targets and assemble the per-night Sight data."""
        per_night: dict[NightIndex, tuple[set[str], dict, dict]] = {}
        planned_nights = self._planned_nights()
        # Stage 1 only feeds TargetInfo, which is built for the planned nights alone; the
        # remaining nights contribute their remaining minutes and nothing else.
        all_target_names: set[str] = set()
        for night_index, observations in filtered_observations.items():
            if night_index not in planned_nights:
                continue
            visible_ids = visibility[night_index][0]
            for obs in observations:
                base = obs.base_target()
                if base is not None and obs.id.id in visible_ids:
                    all_target_names.add(base.name)

        if not any(visible_ids for visible_ids, _ranges, _rem in visibility.values()):
            return {ni: (set(), {}, {}, {}) for ni in filtered_observations}

        stage1: dict = {}
        if all_target_names:
            last_planned = self.time_grid[int(max(planned_nights))].to_datetime().date()
            stage1_end = min(end_date, last_planned)
            with timed('collector.stage1_bulk') as stage1_fetch:
                stage1 = await calc.get_stage1_greedymax_bulk(
                    sorted(all_target_names), site_ids, start_date, stage1_end
                )
            _logger.info(
                f'Sight get_stage1_greedymax_bulk ({len(all_target_names)} targets, '
                f'{start_date}..{stage1_end}) took {stage1_fetch.elapsed:.3f}s'
            )
            if stage1:
                # The arrays start at Sight's night start; the scheduler grid may start
                # elsewhere (a manual night start), so each entry carries its origin.
                site_id_ints = [SITE_KEY_TO_ID[s] for s in site_ids]
                night_starts = await calc.night_repo.get_night_starts(site_id_ints, start_date, stage1_end)
                for target in stage1.values():
                    for entry in target['nights'].values():
                        entry['night_start'] = night_starts.get((SITE_KEY_TO_ID[entry['site']], entry['night_date']))

        # Per-night backward cumulative remaining minutes per observation.
        # The denominator of rem_visibility_frac at night n is the sum of (resource-gated) remaining
        # minutes from night n through the end of the period, so it shrinks toward
        # the end of the run.
        cumulative_by_night = cumulative_remaining_by_night(
            {night_index: rem_min for night_index, (_ids, _ranges, rem_min) in visibility.items()}
        )

        for night_index, (visible_ids, ranges, _rem_min) in visibility.items():
            per_night[night_index] = (visible_ids, stage1, cumulative_by_night.get(night_index, {}), ranges)
        return per_night

    @timed_function('collector.visibility_local')
    def _compute_visibility_locally(
        self,
        parsed_observations: List[Tuple[ProgramID, Observation]],
        obs_with_resources: dict[NightIndex, list[Observation]],
    ) -> None:
        """RT-mode counterpart to ``_load_visibility_from_sight``.

        Computes Stage 1 + Stage 2 in memory for the full window. no DB reads,
        no DB writes. Sequential per (obs, night).

        Uses adapters(shims) to match Sight models.
        """
        num_nights = self.num_nights_calculated
        scheduled_nights, _ = self._split_nights()
        range_end_dt = self.end_vis_time

        # Pre-resolve one site shim per site (doesn't change across nights).
        site_shims = {site: site_shim(site) for site in self.sites}

        # Cache night_events per (site, night_idx); same key is touched once
        # per target otherwise.
        night_event_cache: dict[tuple, object] = {}
        # The offset depends only on (site, night), so warn once per pair rather than per observation.
        realigned: set[tuple] = set()

        def _night_event(site, night_idx: NightIndex):
            key = (site, night_idx)
            ne = night_event_cache.get(key)
            if ne is None:
                night_date = self.time_grid[int(night_idx)].to_datetime().date()
                ne = calculate_night_events_for_night(site_shims[site], night_date)
                night_event_cache[key] = ne
            return ne

        schedulable_by_night = {n_idx: {o.id.id for o in obs_list} for n_idx, obs_list in obs_with_resources.items()}

        computed_counts = {NightIndex(n): 0 for n in range(num_nights)}
        visible_counts = {NightIndex(n): 0 for n in range(num_nights)}
        no_resource_counts = {NightIndex(n): 0 for n in range(num_nights)}
        visible_slot_totals = {NightIndex(n): 0 for n in range(num_nights)}
        not_visible_scheduled = 0

        for p_id, obs in parsed_observations:
            base = obs.base_target()
            if base is None:
                continue
            target = target_shim(base)
            if target is None:
                continue
            program = self.get_program(p_id)

            site = obs.site
            sshim = site_shims[site]

            # Stage 1 + Stage 2 per night. Hold results; rem_visibility_frac
            # needs suffix-sum of remaining_minutes across the whole window.
            # The scheduled nights come first: an observation not visible on any of them is
            # never scored, so the rest of the window is not computed for it.
            per_night: dict[NightIndex, tuple] = {}
            visible_scheduled = False
            for n_idx in range(num_nights):
                if n_idx == scheduled_nights.stop and not visible_scheduled:
                    break
                night_idx = NightIndex(n_idx)
                ne = _night_event(site, night_idx)
                s1 = calculate_stage1(target, sshim, ne)

                has_resources = obs.id.id in schedulable_by_night.get(night_idx, set())
                constraints = stage2_constraints(
                    obs,
                    has_resources=has_resources,
                    can_schedule=has_resources,
                    range_end=range_end_dt,
                    program_start=program.start if program is not None else None,
                    program_end=program.end if program is not None else None,
                )

                s2 = sight_calculate_visibility(
                    alt_bytes=s1.alt,
                    az_bytes=s1.az,
                    airmass_bytes=s1.airmass,
                    hourangle_bytes=s1.hourangle,
                    ra_bytes=s1.ra,
                    dec_bytes=s1.dec,
                    sun_alt_bytes=ne.sun_alt,
                    moon_alt_bytes=ne.moon_alt,
                    moon_ra_bytes=ne.moon_ra,
                    moon_dec_bytes=ne.moon_dec,
                    sun_moon_ang_bytes=ne.sun_moon_ang,
                    moon_dist_bytes=ne.moon_dist,
                    night_start=ne.night_start,
                    night_duration_minutes=ne.night_duration_minutes,
                    constraints=constraints,
                )
                per_night[night_idx] = (ne, s1, s2)
                if n_idx in scheduled_nights and np.asarray(s2.visibility_mask, dtype=bool).any():
                    visible_scheduled = True

            if not visible_scheduled:
                not_visible_scheduled += 1
                continue

            target_info_map: TargetInfoNightIndexMap = self._target_info.setdefault((base.name, obs.id), {})

            # Suffix-sum of remaining_minutes for rem_visibility_frac
            # (same pattern as sight/scripts/dump_sight_targetinfo.py:215-223).
            rem_obs_seconds = (obs.exec_time() - obs.total_used()).total_seconds()
            suffix_min = 0
            suffix_by_night: dict[NightIndex, int] = {}
            for n_idx in reversed(range(num_nights)):
                night_idx = NightIndex(n_idx)
                suffix_min += per_night[night_idx][2].remaining_minutes
                suffix_by_night[night_idx] = suffix_min

            for n_idx in range(num_nights):
                night_idx = NightIndex(n_idx)
                ne, s1, s2 = per_night[night_idx]
                n = ne.night_duration_minutes

                stage1_entry = {
                    'ra': unpack_array(s1.ra, n),
                    'dec': unpack_array(s1.dec, n),
                    'alt': unpack_array(s1.alt, n),
                    'az': unpack_array(s1.az, n),
                    'hourangle': unpack_array(s1.hourangle, n),
                    'airmass': unpack_array(s1.airmass, n),
                }
                denom = suffix_by_night[night_idx]
                rem_frac = (rem_obs_seconds / (denom * 60.0)) if denom > 0 else 0.0
                expected_length = len(self.night_events[site].times[night_idx])

                sched_start = self.night_events[site].times[night_idx][0].to_datetime(timezone.utc)
                start_offset_slots = round((sched_start - ne.night_start).total_seconds() / 60.0)
                if start_offset_slots != 0 and (site, night_idx) not in realigned:
                    realigned.add((site, night_idx))
                    _logger.warning(
                        f'Sight/scheduler night-start offset of {start_offset_slots} slot(s) '
                        f'at {site.name} night {int(night_idx)}; realigning arrays.'
                    )
                ti = build_target_info(stage1_entry, rem_frac, expected_length, start_offset_slots=start_offset_slots)

                # build_target_info defaults visibility_slot_idx to np.arange
                # (every slot visible) for the DB-backed path; override with
                # the real Stage-2 mask here. Align and resize the mask too so
                # it stays consistent with the (possibly shifted/padded) arrays.
                mask = np.asarray(s2.visibility_mask, dtype=bool)
                mask = align_to_start(mask.astype(int), start_offset_slots)
                mask = resize_to(mask, expected_length).astype(bool)
                ti.visibility_slot_idx = np.where(mask)[0]

                computed_counts[night_idx] += 1
                if obs.id.id not in schedulable_by_night.get(night_idx, set()):
                    no_resource_counts[night_idx] += 1
                if mask.any():
                    visible_counts[night_idx] += 1
                    visible_slot_totals[night_idx] += int(mask.sum())
                    self._visible_obs_by_night.setdefault(night_idx, set()).add(obs.id)
                target_info_map[night_idx] = ti

            self._observations[obs.id] = obs, base

        _logger.info(
            f'Local visibility: {not_visible_scheduled}/{len(parsed_observations)} observations not visible '
            f'on any scheduled night, remaining nights skipped for them.'
        )
        for n_idx in range(num_nights):
            night_idx = NightIndex(n_idx)
            _logger.info(
                f'Local visibility night={n_idx}: '
                f'{visible_counts[night_idx]}/{computed_counts[night_idx]} observations visible, '
                f'{visible_slot_totals[night_idx]} visible timeslots in total '
                f'({no_resource_counts[night_idx]} forced empty by the night configuration)'
            )
