# Copyright (c) 2016-2026 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
"""A simulation run is the operation pipeline (EngineRT) planning one night for one request alone."""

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
        engine_cls.return_value.handle_event = AsyncMock(return_value="plans")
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
    event = engine_cls.return_value.handle_event.call_args.args[0]
    # What "generate plan" sends in operation: a user request from the start of the night.
    assert isinstance(event, OnDemandScheduleEvent)
    assert event.time is None
    assert event.requested_by_user
    assert "by Ada" in event.description


@pytest.mark.asyncio
async def test_two_runs_share_no_timeline():
    with patch("scheduler.engine.simulation_run.EngineRT") as engine_cls:
        engine_cls.return_value.handle_event = AsyncMock()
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
