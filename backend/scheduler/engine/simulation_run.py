# Copyright (c) 2016-2024 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
"""
One-off simulation runs: the operation pipeline (EngineRT) planning one or more nights for one
request, apart from the server's scheduler process and from every other request.
"""

from typing import Optional, Sequence

from lucupy.minimodel import ALL_SITES

from scheduler.core.builder.modes import SIMULATION_RUN_PROFILE, SchedulerModes
from scheduler.core.events.queue import NightlyTimelineStore
from scheduler.core.events.queue.scheduler_queue_client import SchedulerQueue
from scheduler.core.events.queue.events import OnDemandScheduleEvent
from scheduler.night_monitor.event_sources import WeatherEventSource
from scheduler.services import logger_factory

from .engineRT import EngineRT
from .params import BuildParameters, SchedulerParameters
from .simulated_weather import WeatherChange, WeatherChangeKind, assign_weather_changes
from .simulation_events import simulation_run_events

__all__ = ['run_simulation_plan']

_logger = logger_factory.create_logger(__name__)


async def run_simulation_plan(
    params: SchedulerParameters,
    run_id: str,
    requested_by: str = '',
    weather_source: Optional[WeatherEventSource] = None,
    weather_changes: Sequence[WeatherChange] = (),
):
    """
    Plan ``params.num_nights_to_schedule`` nights for both sites the way the operation process
    plans, for this request alone: with the same engine, event loop and rules.

    A private EngineRT (SIMULATION_RUN_PROFILE) builds the pipeline once from GPP data
    (SimulationBuilder, SIM services), so the ODB is read once, and reads the current weather.
    Its queue is then filled with every event of the run at once (simulation_run_events): each
    site's evening and morning twilight of every night, the end of every night and the weather
    changes. The engine's event loop takes them out by time and handles each as operation does,
    except that every event inside a night plans its site, and each plan a site gives up is
    charged with time accounting as if observed (up to the next plan, or the end of the night),
    so later plans only see what is left. Weather stays as the last change left it; until the
    first one, it is the current weather.

    It reads the request's own build parameters instead of the server's shared ones, starts from
    an empty timeline and publishes nothing: the plans only go back to the caller.

    Args:
        params: the run's parameters. Its mode must be SIMULATION, and it plans both sites, as
            operation does.
        run_id: names the run in the logs, the plan interlock and the plan archive.
        requested_by: who asked, for the event description (" by <name>", or empty).
        weather_source: where the current weather is read. Defaults to the WEATHER_URL service.
        weather_changes: the run's weather (see simulated_weather.assign_weather_changes). One
            before a night sets the conditions the night starts with, one during a night plans its
            site again from then on, and one outside the run's nights is ignored.

    Returns:
        NewNightPlans: the plans of every night from ``params.start``.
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
    queue = SchedulerQueue(time_ordered=True)
    engine = EngineRT(
        params,
        scheduler_queue=queue,
        process_id=f'simulation-run-{run_id}',
        weather_source=weather_source if weather_source is not None else WeatherEventSource(None),
        nightly_timeline_store=NightlyTimelineStore(),
        build_params=build_params,
        profile=SIMULATION_RUN_PROFILE,
    )
    nights = params.num_nights_to_schedule
    event = OnDemandScheduleEvent(
        site=None,
        description=f'Simulation run of {nights} night{"s" if nights != 1 else ""} requested{requested_by}'
        + (f' ({len(weather_changes)} weather changes)' if weather_changes else ''),
        time=None,
        requested_by_user=True,
    )
    await engine.prepare(event)

    windows = engine.night_windows()
    used = []
    for assigned in assign_weather_changes(weather_changes, windows):
        if assigned.kind is WeatherChangeKind.IGNORED:
            _logger.info(
                f'Weather change at {assigned.change.site.name}, {assigned.change.time} ignored: {assigned.note}'
            )
        else:
            used.append(assigned.change)
    events = simulation_run_events(windows, used)
    for run_event in events:
        await queue.add_schedule_event(run_event)
    _logger.info(f'Simulation run {run_id}: {len(events)} events queued, {len(used)} of them weather changes.')

    # The operation process's event loop, until the queue is empty.
    await engine.run()
    return await engine.night_plans(event)
