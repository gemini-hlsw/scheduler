# Copyright (c) 2016-2026 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
"""The engine core and what each mode's engine does differently with it."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from lucupy.minimodel import Site

from scheduler.core.builder.modes import SchedulerModes
from scheduler.core.events.queue import NightlyTimelineStore
from datetime import datetime, UTC

from scheduler.core.events.queue.events import EndOfNightEvent, OnDemandScheduleEvent
from scheduler.engine.engineRT import EngineRT
from scheduler.engine.multi_night_engine import MultiNightEngine
from scheduler.engine.realtime_engine import RealTimeEngine


def _engine(engine_class, store=None):
    params = MagicMock()
    params.mode = SchedulerModes.OPERATION if engine_class is RealTimeEngine else SchedulerModes.SIMULATION
    params.sites = frozenset({Site.GN})
    return engine_class(
        params,
        scheduler_queue=MagicMock(),
        process_id="test",
        weather_source=MagicMock(),
        nightly_timeline_store=store if store is not None else NightlyTimelineStore(),
        plan_archive=MagicMock(),
    )


def test_the_core_cannot_run_without_a_mode():
    with pytest.raises(TypeError):
        _engine(EngineRT)


@pytest.mark.parametrize(("engine_class", "plans"), [(RealTimeEngine, False), (MultiNightEngine, True)])
def test_only_a_multi_night_run_plans_for_events_nobody_asked_for(engine_class, plans):
    """Operation waits for an operator; a multi-night run keeps the core's rule."""
    now = datetime(2026, 8, 26, 6, 0, tzinfo=UTC)
    idle = OnDemandScheduleEvent(site=Site.GN, time=now, description="Scheduler idle at GN")
    request = OnDemandScheduleEvent(site=None, time=now, description="On demand", requested_by_user=True)
    engine = _engine(engine_class)

    assert engine.triggers_plan(idle) is plans
    assert engine.triggers_plan(request) is True


@pytest.mark.parametrize(("engine_class", "proposes"), [(RealTimeEngine, True), (MultiNightEngine, False)])
def test_only_operation_proposes_a_plan_while_another_is_in_effect(engine_class, proposes):
    store = MagicMock()
    store.plan_in_effect.return_value = True

    assert _engine(engine_class, store)._proposes_plan() is proposes


@pytest.mark.parametrize("engine_class", [RealTimeEngine, MultiNightEngine])
def test_the_first_plan_of_a_night_takes_effect_in_every_mode(engine_class):
    store = MagicMock()
    store.plan_in_effect.return_value = False

    assert _engine(engine_class, store)._proposes_plan() is False


@pytest.mark.asyncio
async def test_operation_waits_for_the_next_night_and_a_multi_night_run_returns():
    end_of_night = EndOfNightEvent(site=None, time=None, description="End of night")

    operation = _engine(RealTimeEngine)
    # Still consuming after the end of the night: stopped by the next call.
    operation.scheduler_queue.consume_events = AsyncMock(side_effect=[(end_of_night, None), asyncio.CancelledError()])
    with pytest.raises(asyncio.CancelledError):
        await operation.run()
    assert operation.scheduler_queue.consume_events.await_count == 2

    simulation = _engine(MultiNightEngine)
    simulation.scp = MagicMock()
    simulation.scheduler_queue.consume_events = AsyncMock(return_value=(end_of_night, None))
    await simulation.run()
    assert simulation.scheduler_queue.consume_events.await_count == 1
