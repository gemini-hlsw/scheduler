# Copyright (c) 2016-2024 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
"""
One-off simulation runs: the operation pipeline (EngineRT) computing a single plan for one
request, apart from the server's scheduler process and from every other request.
"""

from typing import Optional

from lucupy.minimodel import ALL_SITES

from scheduler.core.builder.modes import SchedulerModes
from scheduler.core.events.queue import NightlyTimelineStore
from scheduler.core.events.queue.events import OnDemandScheduleEvent
from scheduler.night_monitor.event_sources import WeatherEventSource
from scheduler.services import logger_factory

from .engineRT import EngineRT
from .params import BuildParameters, SchedulerParameters

__all__ = ['run_simulation_plan']

_logger = logger_factory.create_logger(__name__)


async def run_simulation_plan(
    params: SchedulerParameters,
    run_id: str,
    requested_by: str = '',
    weather_source: Optional[WeatherEventSource] = None,
):
    """
    Compute the plan for one night and both sites the way the operation process does, for this
    request alone.

    A private EngineRT builds the pipeline from GPP data (SimulationBuilder, SIM services) and
    plans from the start of the night, as "generate plan" does in operation. It reads the
    request's own build parameters instead of the server's shared ones, starts from an empty
    timeline instead of the plan in effect, and publishes nothing: the plan only goes back to
    the caller. The current weather is read from the weather service, as in operation.

    Args:
        params: the run's parameters. Its mode must be SIMULATION, and it plans one night for both
            sites, as operation does.
        run_id: names the run in the logs, the plan interlock and the plan archive.
        requested_by: who asked, for the event description (" by <name>", or empty).
        weather_source: where the current weather is read. Defaults to the WEATHER_URL service.

    Returns:
        NewNightPlans: the plan for the night of ``params.start``.
    """
    if params.mode is not SchedulerModes.SIMULATION:
        raise ValueError(f'A simulation run cannot run in {params.mode.name} mode.')
    if params.sites != ALL_SITES:
        # As in operation, every plan covers both sites.
        raise ValueError('A simulation run plans both sites, as the operation process does.')

    build_params = BuildParameters(
        visibility_start=params.start,
        visibility_end=params.end,
        program_list=params.programs_list,
    )
    engine = EngineRT(
        params,
        scheduler_queue=None,
        process_id=f'simulation-run-{run_id}',
        weather_source=weather_source if weather_source is not None else WeatherEventSource(None),
        nightly_timeline_store=NightlyTimelineStore(),
        build_params=build_params,
    )
    # time=None plans from the start of the night, like "generate plan" in operation.
    event = OnDemandScheduleEvent(
        site=None,
        description=f'Simulation run requested{requested_by} (start of night)',
        time=None,
        requested_by_user=True,
    )
    return await engine.handle_event(event)
