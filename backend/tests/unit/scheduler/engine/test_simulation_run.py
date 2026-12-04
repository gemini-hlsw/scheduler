# Copyright (c) 2016-2026 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
"""A simulation run is the operation pipeline (EngineRT) planning one or more nights for one request alone."""

from datetime import datetime, UTC
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from lucupy.minimodel import ALL_SITES, Site

from scheduler.core.builder.modes import SchedulerModes
from scheduler.core.components.ranker import RankerParameters
from scheduler.core.events.queue import NightlyTimelineStore
from scheduler.core.events.queue.events import OnDemandScheduleEvent
from scheduler.engine.engineRT import EngineRT
from scheduler.engine.params import BuildParameters, SchedulerParameters
from scheduler.engine.simulation_run import run_simulation_plan

_START = datetime(2026, 12, 2, 0, 0, tzinfo=UTC)
_END = datetime(2026, 12, 12, 0, 0, tzinfo=UTC)


def _params(mode: SchedulerModes = SchedulerModes.SIMULATION, sites=ALL_SITES) -> SchedulerParameters:
    return SchedulerParameters(_START, _END, sites, mode, RankerParameters(), False, 1, ["p-1", "p-2"])


@pytest.mark.asyncio
async def test_a_run_plans_from_the_start_of_night_with_its_own_state():
    with patch("scheduler.engine.simulation_run.EngineRT") as engine_cls:
        engine_cls.return_value.plan_nights = AsyncMock(return_value="plans")
        result = await run_simulation_plan(_params(), "abc", " by Ada", weather_source=MagicMock())

    assert result == "plans"
    kwargs = engine_cls.call_args.kwargs
    # The request's own build parameters, never the server's shared ones.
    assert kwargs["build_params"].visibility_start == _START
    assert kwargs["build_params"].visibility_end == _END
    assert kwargs["build_params"].program_list == ["p-1", "p-2"]
    # A timeline of its own, so it neither stitches onto nor replaces the process's plan.
    assert isinstance(kwargs["nightly_timeline_store"], NightlyTimelineStore)
    assert kwargs["process_id"] == "simulation-run-abc"
    event = engine_cls.return_value.plan_nights.call_args.args[0]
    # What "generate plan" sends in operation: a user request from the start of the night.
    assert isinstance(event, OnDemandScheduleEvent)
    assert event.time is None
    assert event.requested_by_user
    assert "by Ada" in event.description


@pytest.mark.asyncio
async def test_two_runs_share_no_timeline():
    with patch("scheduler.engine.simulation_run.EngineRT") as engine_cls:
        engine_cls.return_value.plan_nights = AsyncMock()
        await run_simulation_plan(_params(), "one", weather_source=MagicMock())
        await run_simulation_plan(_params(), "two", weather_source=MagicMock())

    first, second = (c.kwargs["nightly_timeline_store"] for c in engine_cls.call_args_list)
    assert first is not second


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [SchedulerModes.OPERATION, SchedulerModes.VALIDATION])
async def test_only_simulation_runs(mode):
    with pytest.raises(ValueError):
        await run_simulation_plan(_params(mode), "abc", weather_source=MagicMock())


@pytest.mark.asyncio
@pytest.mark.parametrize("site", [Site.GN, Site.GS])
async def test_a_run_plans_both_sites(site):
    """As in operation: every plan covers both sites."""
    with patch("scheduler.engine.simulation_run.EngineRT") as engine_cls:
        with pytest.raises(ValueError, match="both sites"):
            await run_simulation_plan(_params(sites=frozenset({site})), "abc", weather_source=MagicMock())
    engine_cls.assert_not_called()


def _engine(build_params=None) -> EngineRT:
    params = MagicMock()
    params.mode = SchedulerModes.SIMULATION
    return EngineRT(
        params,
        scheduler_queue=None,
        process_id="test",
        weather_source=MagicMock(),
        nightly_timeline_store=NightlyTimelineStore(),
        plan_archive=MagicMock(),
        build_params=build_params,
    )


@pytest.mark.asyncio
async def test_an_engine_given_build_parameters_ignores_the_shared_ones():
    own = BuildParameters(visibility_start=_START, program_list=["p-1"])
    with patch("scheduler.engine.engineRT.build_params_store") as store:
        store.get = AsyncMock(return_value=BuildParameters())
        assert await _engine(own)._build_params() is own
    store.get.assert_not_called()


@pytest.mark.asyncio
async def test_the_operation_process_reads_the_shared_build_parameters():
    shared = BuildParameters(program_list=["p-9"])
    with patch("scheduler.engine.engineRT.build_params_store") as store:
        store.get = AsyncMock(return_value=shared)
        assert await _engine()._build_params() is shared


def test_a_night_is_planned_then_charged_as_observed():
    """Each night is planned as operation plans one, then charged, so the Collector marks what
    it observed before the next night is selected."""
    engine = _engine()
    engine.params.sites = ALL_SITES
    calls = []
    plans = MagicMock(night_idx=2)
    plans.plans = {}
    engine.scp = MagicMock()
    engine.scp.run_rt.side_effect = lambda *a, **k: calls.append(("plan", k["night_idx"])) or plans
    accountant = engine.scp.collector.time_accountant
    accountant.set_current.side_effect = lambda site, night: calls.append(("night", site, night))
    engine.scp.collector.time_accounting.side_effect = lambda **k: calls.append(("charge", k["plans"], k["sites"]))

    assert engine._plan_and_charge_night({}, 2) is plans

    assert calls[0] == ("plan", 2)
    charged = [c for c in calls if c[0] == "charge"]
    assert {site for c in charged for site in c[2]} == set(ALL_SITES)
    assert all(c[1] is plans for c in charged)
    assert {c[2] for c in calls if c[0] == "night"} == {2}


@pytest.mark.asyncio
async def test_every_night_is_planned_in_order_from_what_the_previous_left():
    from contextlib import asynccontextmanager

    engine = _engine()
    engine.params.sites = ALL_SITES
    engine.params.night_indices = frozenset({2, 0, 1})
    engine.build = AsyncMock()
    engine.clear_timelines_if_needed = AsyncMock()
    engine.init_variant = AsyncMock()
    engine.scp = MagicMock()
    engine._compute_event_start_timeslot = AsyncMock(
        side_effect=lambda event, night: {site: {night: 0} for site in ALL_SITES}
    )
    planned = []

    def plan(start_timeslot, night_idx):
        planned.append(night_idx)
        result = MagicMock(night_idx=night_idx)
        result.plans = {site: MagicMock(visits=[]) for site in ALL_SITES}
        return result

    engine._plan_and_charge_night = plan
    timeline = MagicMock()

    @asynccontextmanager
    async def mutate():
        yield timeline

    engine.nightly_timeline_store = MagicMock(mutate=mutate)
    with (
        patch("scheduler.engine.engineRT.StatCalculator"),
        patch("scheduler.engine.engineRT.SNightTimelines"),
        patch("scheduler.engine.engineRT.SRunSummary"),
        patch("scheduler.engine.engineRT.NewNightPlans", return_value="plans"),
    ):
        result = await engine._compute_nights_plan(OnDemandScheduleEvent(site=None, time=None, description="run"))

    assert result == "plans"
    # Built (and the ODB read) once for every night.
    engine.build.assert_awaited_once()
    assert planned == [0, 1, 2]
    assert sorted({c.args[0] for c in timeline.add.call_args_list}) == [0, 1, 2]
    engine.plan_archive.record_plan.assert_called_once()
