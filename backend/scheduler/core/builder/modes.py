# Copyright (c) 2016-2024 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
import os
from dataclasses import dataclass
from enum import Enum
from typing import Optional, final

import strawberry  # noqa

from scheduler.core.sources.sources import Sources
from .simulationbuilder import SimulationBuilder
from .operationbuilder import OperationBuilder
from .schedulerbuilder import SchedulerBuilder
from .validationbuilder import ValidationBuilder
from scheduler.core.events.queue import EventQueue


__all__ = [
    'SchedulerModes',
    'RealtimeProfile',
    'REALTIME_MODES',
    'SIMULATION_RUN_PROFILE',
    'realtime_profile',
    'dispatch_with',
]

from ..sources import Origins


@final
@strawberry.enum
class SchedulerModes(Enum):
    """Scheduler modes available:

    - OPERATION
    - SIMULATION
    - VALIDATION

    """

    OPERATION = 'operation'
    SIMULATION = 'simulation'
    VALIDATION = 'validation'


try:
    mode_env = os.environ.get("SCHEDULER_MODE")

    match mode_env:
        case "REALTIME":
            app_mode = SchedulerModes.OPERATION
        case "SIMULATION":
            app_mode = SchedulerModes.SIMULATION
        case "VALIDATION":
            app_mode = SchedulerModes.VALIDATION
        case _:
            raise ValueError("Missing env var for SCHEDULER_MODE")
except ValueError:
    app_mode = SchedulerModes.VALIDATION

is_operation = app_mode == SchedulerModes.OPERATION
is_simulation = app_mode == SchedulerModes.SIMULATION
is_validation = app_mode == SchedulerModes.VALIDATION


@final
@dataclass(frozen=True)
class RealtimeProfile:
    """
    How a real-time scheduler process (EngineRT and its night monitor) behaves in a mode.

    Operation and simulation share the real-time architecture; every way they differ is a
    field here, read by the process instead of checking the mode. Simulation starts as a copy
    of operation, so to make them differ, change a field of SIMULATION's profile.
    """

    # Night events reach the engine when their time comes (True), or all at once when the
    # night starts (False), so a whole night replays without waiting for it.
    real_time_events: bool
    # Only an operator's request computes a plan (True); weather, ODB, resource, twilight and
    # idle events are recorded but leave the plan alone. False: every event computes a plan.
    plan_only_on_request: bool
    # At the end of the night the process waits for the next night (True) or stops (False).
    continue_after_night_end: bool
    # How the pipeline learns what has been observed. True: it is built again from the ODB for
    # every plan, and reads the current weather each time. False: it is built once (call
    # EngineRT.prepare), and each plan a site gives up is charged with time accounting as if
    # observed: up to the next plan of the site, or to the end of its night.
    rebuild_on_every_plan: bool = True
    # A night's later plans wait for an operator to accept them (True) or take effect at once (False).
    propose_replans: bool = True
    # Plans are published (True): the Night Monitor follows them, every UI gets them, the plan
    # archive keeps each one, a failed plan is reported to the UIs and the night's timeline is
    # cleared when it ends. False: they stay in the engine's timeline, which outlives the night,
    # for the caller to read once the run ends (EngineRT.night_plans), and a failure ends the run.
    publish_plans: bool = True
    # The process stops once its queue is empty (True) instead of waiting for more events.
    stop_when_idle: bool = False


_OPERATION_PROFILE = RealtimeProfile(
    real_time_events=True,
    plan_only_on_request=True,
    continue_after_night_end=True,
)

# A one-off simulation run (engine/simulation_run.py): the same engine and event loop, fed from
# a queue filled with all its events at once, ordered by time. Every event inside a night plans,
# the pipeline is built once for all its nights, and the plans only go back to the caller.
SIMULATION_RUN_PROFILE = RealtimeProfile(
    real_time_events=False,
    plan_only_on_request=False,
    continue_after_night_end=True,
    rebuild_on_every_plan=False,
    propose_replans=False,
    publish_plans=False,
    stop_when_idle=True,
)

_REALTIME_PROFILES = {
    SchedulerModes.OPERATION: _OPERATION_PROFILE,
    # Same as operation for now.
    SchedulerModes.SIMULATION: _OPERATION_PROFILE,
}

# The modes that run a real-time scheduler process.
REALTIME_MODES = frozenset(_REALTIME_PROFILES)


def realtime_profile(mode: SchedulerModes) -> RealtimeProfile:
    """The behavior of a real-time process in this mode. Validation has no real-time process."""
    try:
        return _REALTIME_PROFILES[mode]
    except KeyError:
        raise ValueError(f'{mode.name} mode has no real-time scheduler process.') from None


def dispatch_with(
    sources: Sources, events: Optional[EventQueue], mode: Optional[SchedulerModes] = None
) -> SchedulerBuilder:
    """The builder for a mode, with the sources set to its data origin. The mode defaults to the server's."""
    match mode or app_mode:
        case SchedulerModes.VALIDATION:
            sources.set_origin(Origins.OCS())
            return ValidationBuilder(sources, events)
        case SchedulerModes.SIMULATION:
            sources.set_origin(Origins.SIM())
            return SimulationBuilder(sources, events)
        case SchedulerModes.OPERATION:
            sources.set_origin(Origins.OPS())
            return OperationBuilder(sources, events)
