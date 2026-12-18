# Copyright (c) 2016-2024 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
import os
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
    'REALTIME_MODES',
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


# The modes that run a real-time scheduler process (a RealTimeEngine and its Night Monitor).
# They run it the same way; validation has none.
REALTIME_MODES = frozenset({SchedulerModes.OPERATION, SchedulerModes.SIMULATION})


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
