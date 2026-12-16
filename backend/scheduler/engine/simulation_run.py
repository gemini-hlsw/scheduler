# Copyright (c) 2016-2024 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
"""
One-off simulation runs: the operation pipeline (EngineRT) planning one or more nights for one
request, apart from the server's scheduler process and from every other request.
"""

import asyncio
from typing import AsyncIterator, Optional, Sequence

from lucupy.minimodel import ALL_SITES

from scheduler.core.builder.modes import SIMULATION_RUN_PROFILE, SchedulerModes
from scheduler.core.events.queue import NightlyTimelineStore
from scheduler.core.events.queue.scheduler_queue_client import SchedulerQueue
from scheduler.core.events.queue.events import OnDemandScheduleEvent
from scheduler.night_monitor.event_sources import WeatherEventSource
from scheduler.graphql_mid.types import NightPlansResponse
from scheduler.services import logger_factory
from scheduler.shared_queue import last_plan_responses, pending_plan_responses, plan_response_subscribers

from .engineRT import EngineRT
from .params import BuildParameters, SchedulerParameters
from .multi_night_manager import MultiNightManager
from .simulated_weather import WeatherChange

__all__ = ['run_simulation_plan']

_logger = logger_factory.create_logger(__name__)


async def run_simulation_plan(
    params: SchedulerParameters,
    run_id: str,
    requested_by: str = '',
    weather_source: Optional[WeatherEventSource] = None,
    weather_changes: Sequence[WeatherChange] = (),
) -> AsyncIterator[NightPlansResponse]:
    """
    Simulate ``params.num_nights_to_schedule`` nights for both sites with the operation engine,
    for this request alone, sending each plan as soon as it is computed.

    A private EngineRT (SIMULATION_RUN_PROFILE) plans one night as the operation process does:
    it takes the night's events off its queue one at a time (each site's evening and morning
    twilight, the weather changes, the end of the night), computes a plan for every event inside
    the night and sends it to its subscribers at once, like operation's plans to the UIs. A
    MultiNightManager builds the pipeline once from GPP data (SimulationBuilder, SIM services),
    so the ODB is read once, and runs the engine night after night; each plan a site gives up
    is charged with time accounting as if observed, so later plans only see what is left. The
    weather starts as the current one, and stays as each change leaves it.

    It reads the request's own build parameters instead of the server's shared ones and starts
    from an empty timeline, which keeps every night: each plan sent carries the nights before it.

    Args:
        params: the run's parameters. Its mode must be SIMULATION, and it plans both sites, as
            operation does.
        run_id: names the run in the logs, the plan interlock and the plan archive.
        requested_by: who asked, for the event description (" by <name>", or empty).
        weather_source: where the current weather is read. Defaults to the WEATHER_URL service.
        weather_changes: the run's weather (see simulated_weather.assign_weather_changes). One
            before a night sets the conditions the night starts with, one during a night plans its
            site again from then on, and one outside the run's nights is ignored.

    Yields:
        NewNightPlans after every plan (or NightPlansError for a plan that failed, after which the
        night goes on, as in operation), then every night's plans once all are simulated, which
        the plan archive keeps. Closing the generator stops the run.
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
    process_id = f'simulation-run-{run_id}'
    engine = EngineRT(
        params,
        scheduler_queue=queue,
        process_id=process_id,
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

    # The engine sends its plans as the operation one does: to its process's subscribers.
    plans: asyncio.Queue = asyncio.Queue()
    plan_response_subscribers[process_id] = {plans}
    run = asyncio.create_task(MultiNightManager(engine, queue).run(event, weather_changes))
    try:
        while True:
            next_plan = asyncio.ensure_future(plans.get())
            await asyncio.wait({next_plan, run}, return_when=asyncio.FIRST_COMPLETED)
            if next_plan.done():
                yield next_plan.result()
                continue
            next_plan.cancel()
            # Sent before the run ended, so before its result.
            while not plans.empty():
                yield plans.get_nowait()
            yield run.result()
            return
    finally:
        if not run.done():
            run.cancel()
        plan_response_subscribers.pop(process_id, None)
        last_plan_responses.pop(process_id, None)
        pending_plan_responses.pop(process_id, None)
