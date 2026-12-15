# Copyright (c) 2016-2024 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause

from datetime import datetime

import strawberry  # noqa
from strawberry.file_uploads import Upload  # noqa
from typing import Optional, List

from lucupy.minimodel import Site

from .scalars import Sites
from scheduler.core.builder.modes import SchedulerModes
from scheduler.core.components.ranker import RankerName


@strawberry.input
class SimWeatherChangeInput:
    """
    The weather at a site from a given time on, for a simulation run (see simulationWeatherChanges).
    IQ, CC and WV are percentiles as fractions (0.7 is IQ70); WV null is WV ANY.
    """

    site: strawberry.enum(Site)
    time: datetime
    iq: float
    cc: float
    wv: Optional[float] = None
    wind_direction: float = 0.0
    wind_speed: float = 0.0


@strawberry.input
class CreateNewScheduleInput:
    """
    Input for creating a new schedule.
    """

    start_time: str
    end_time: str
    sites: Sites
    mode: SchedulerModes
    semester_visibility: bool = True
    num_nights_to_schedule: Optional[int] = None
    thesis_factor: Optional[float] = 1.1
    power: Optional[int] = 2
    met_power: Optional[float] = 1.0
    vis_power: Optional[float] = 1.0
    wha_power: Optional[float] = 1.0
    air_power: Optional[float] = 0.0
    programs: Optional[List[str]] = None
    # Which Ranker scores this run. VALIDATION only; null uses config.ranker.name.
    # Note the *_power fields mean different things per Ranker - see RankerParameters.
    ranker: Optional[RankerName] = None
    # SIMULATION only: the run's weather. A change at a night's start sets the conditions the
    # night starts with; one during a night plans its site again. Null: the current weather.
    weather_changes: Optional[List[SimWeatherChangeInput]] = None


@strawberry.input
class UseFilesSourceInput:
    service: str
    sites: Sites
    calendar: Optional[Upload] = None
    gmos_fpus: Optional[Upload] = None
    gmos_gratings: Optional[Upload] = None
    faults: Optional[Upload] = None
    eng_tasks: Optional[Upload] = None
    weather_closures: Optional[Upload] = None


@strawberry.input
class NewFault:
    reason: str
    instrument: str  # change to enum
    start: datetime  # for Fault event
    end: datetime  # for ResumeNight event


@strawberry.input
class AddEventInput:
    events: List[NewFault]
