# Copyright (c) 2016-2026 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
"""A simulation run is the operation engine (EngineRT) and its event loop, fed every event of one request at once."""

from contextlib import asynccontextmanager
from datetime import datetime, timedelta, UTC
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from lucupy.minimodel import ALL_SITES, Site

from scheduler.core.builder.modes import SIMULATION_RUN_PROFILE, SchedulerModes
from scheduler.core.components.ranker import RankerParameters
from scheduler.core.events.queue import NightlyTimelineStore
from scheduler.core.events.queue.events import EveningTwilightEvent, OnDemandScheduleEvent
from scheduler.core.events.queue.scheduler_queue_client import SchedulerQueue
from scheduler.engine.engineRT import EngineRT
from scheduler.engine.params import BuildParameters, SchedulerParameters
from scheduler.engine.simulated_weather import NightWindow, WeatherChange
from scheduler.engine.simulation_events import simulation_run_events
from scheduler.engine.simulation_run import run_simulation_plan

_START = datetime(2026, 12, 2, 0, 0, tzinfo=UTC)
_END = datetime(2026, 12, 12, 0, 0, tzinfo=UTC)


def _params(mode: SchedulerModes = SchedulerModes.SIMULATION, sites=ALL_SITES) -> SchedulerParameters:
    return SchedulerParameters(_START, _END, sites, mode, RankerParameters(), False, 1, ["p-1", "p-2"])


_GN_WINDOWS = [
    NightWindow(n, Site.GN, _START + timedelta(days=n, hours=5), _START + timedelta(days=n, hours=15)) for n in (0, 1)
]
_GS_WINDOWS = [
    NightWindow(n, Site.GS, _START + timedelta(days=n, hours=-1), _START + timedelta(days=n, hours=9)) for n in (0, 1)
]
_WINDOWS = _GS_WINDOWS + _GN_WINDOWS


def _drain(queue: SchedulerQueue):
    events = []
    while not queue.empty():
        events.append(queue._queue.get_nowait()[-1])
    return events


def _patched_engine():
    patcher = patch("scheduler.engine.simulation_run.EngineRT")
    engine_cls = patcher.start()
    engine = engine_cls.return_value
    engine.prepare = AsyncMock()
    engine.run = AsyncMock()
    engine.night_plans = AsyncMock(return_value="plans")
    engine.night_windows.return_value = _WINDOWS
    return patcher, engine_cls


@pytest.mark.asyncio
async def test_a_run_feeds_the_operation_event_loop_with_its_own_state():
    patcher, engine_cls = _patched_engine()
    try:
        result = await run_simulation_plan(_params(), "abc", " by Ada", weather_source=MagicMock())
    finally:
        patcher.stop()

    assert result == "plans"
    kwargs = engine_cls.call_args.kwargs
    # The request's own build parameters, never the server's shared ones.
    assert kwargs["build_params"].visibility_start == _START
    assert kwargs["build_params"].visibility_end == _END
    assert kwargs["build_params"].program_list == ["p-1", "p-2"]
    # A timeline of its own, so it neither stitches onto nor replaces the process's plan.
    assert isinstance(kwargs["nightly_timeline_store"], NightlyTimelineStore)
    assert kwargs["process_id"] == "simulation-run-abc"
    assert kwargs["profile"] is SIMULATION_RUN_PROFILE
    engine = engine_cls.return_value
    # Built once, then the same loop as operation, then the plans of every night.
    event = engine.prepare.call_args.args[0]
    assert isinstance(event, OnDemandScheduleEvent)
    assert event.requested_by_user
    assert "by Ada" in event.description
    engine.run.assert_awaited_once()
    engine.night_plans.assert_awaited_once_with(event)
    # Every night of every site starts and ends, then the night ends.
    events = _drain(kwargs["scheduler_queue"])
    assert [type(e).__name__ for e in events].count("EveningTwilightEvent") == 4
    assert [type(e).__name__ for e in events].count("MorningTwilightEvent") == 4
    assert [type(e).__name__ for e in events].count("EndOfNightEvent") == 2
    assert [e.time for e in events] == sorted(e.time for e in events)


@pytest.mark.asyncio
async def test_a_run_queues_the_weather_changes_it_uses():
    used = WeatherChange(site=Site.GS, time=_START + timedelta(hours=3), variant=MagicMock())
    ignored = WeatherChange(site=Site.GN, time=_START + timedelta(days=5), variant=MagicMock())
    patcher, engine_cls = _patched_engine()
    try:
        await run_simulation_plan(_params(), "abc", weather_source=MagicMock(), weather_changes=[used, ignored])
    finally:
        patcher.stop()

    events = _drain(engine_cls.call_args.kwargs["scheduler_queue"])
    weather = [e for e in events if type(e).__name__ == "WeatherChangeEvent"]
    assert [(e.site, e.time, e.variant_change) for e in weather] == [(used.site, used.time, used.variant)]


@pytest.mark.asyncio
async def test_two_runs_share_no_timeline():
    patcher, engine_cls = _patched_engine()
    try:
        await run_simulation_plan(_params(), "one", weather_source=MagicMock())
        await run_simulation_plan(_params(), "two", weather_source=MagicMock())
    finally:
        patcher.stop()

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


def _engine(build_params=None, queue=None) -> EngineRT:
    params = MagicMock()
    params.mode = SchedulerModes.SIMULATION
    return EngineRT(
        params,
        scheduler_queue=queue,
        process_id="test",
        weather_source=MagicMock(),
        nightly_timeline_store=NightlyTimelineStore(),
        plan_archive=MagicMock(),
        build_params=build_params,
        profile=SIMULATION_RUN_PROFILE,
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


@pytest.fixture
def _quiet_coordination():
    """The aggregator interlock is not what these tests are about."""
    with patch("scheduler.engine.engineRT.coordination") as coord:
        coord.wait_until_aggregator_idle = AsyncMock()
        coord.signal_plan_in_progress = AsyncMock()
        coord.signal_plan_done = AsyncMock()
        yield coord


def _run_engine():
    """An engine of the simulation run profile, over a pipeline of two nights that is not real."""
    queue = SchedulerQueue(time_ordered=True)
    engine = _engine(queue=queue)
    engine.params.sites = ALL_SITES
    engine.params.night_indices = frozenset({0, 1})
    engine.build = AsyncMock()
    engine.clear_timelines_if_needed = AsyncMock()
    engine.init_variant = AsyncMock()
    windows = {(w.site, w.night_idx): (w.start, w.end) for w in _WINDOWS}
    engine.calls = []

    async def build():
        engine.scp = MagicMock()
        engine.scp.collector.get_night_length.side_effect = lambda site, night: windows[(site, night)]
        engine.scp.selector.update_site_variant.side_effect = lambda site, v: engine.calls.append(("weather", site, v))

        def run_rt(start_timeslot, ongoing, night_idx):
            plans = MagicMock(night_idx=night_idx)
            plans.plans = {site: MagicMock(visits=[]) for site in ALL_SITES}
            engine.calls.append(("plan", night_idx, plans))
            return plans

        engine.scp.run_rt.side_effect = run_rt

    engine.build.side_effect = build
    # A night's start is its first timeslot; anything later, the tenth.
    engine._compute_event_start_timeslot = AsyncMock(
        side_effect=lambda event, night: {
            site: {night: 0 if isinstance(event, EveningTwilightEvent) else 10} for site in ALL_SITES
        }
    )
    engine._charge = MagicMock(
        side_effect=lambda plans, site, end=None: engine.calls.append(("charge", site, plans, end))
    )
    engine.timeline = MagicMock()

    @asynccontextmanager
    async def mutate():
        yield engine.timeline

    engine.nightly_timeline_store = MagicMock(mutate=mutate)
    return engine, queue


async def _run(engine, queue, weather_changes=()):
    event = OnDemandScheduleEvent(site=None, time=None, description="run", requested_by_user=True)
    await engine.prepare(event)
    for e in simulation_run_events(engine.night_windows(), weather_changes):
        await queue.add_schedule_event(e)
    await engine.run()
    with (
        patch("scheduler.engine.engineRT.StatCalculator"),
        patch("scheduler.engine.engineRT.SNightTimelines"),
        patch("scheduler.engine.engineRT.SRunSummary"),
        patch("scheduler.engine.engineRT.NewNightPlans", return_value="plans"),
    ):
        return await engine.night_plans(event)


@pytest.mark.asyncio
async def test_every_site_night_is_planned_at_its_start_and_charged_at_its_end(_quiet_coordination):
    engine, queue = _run_engine()

    assert await _run(engine, queue) == "plans"

    # Built (and the ODB read) once for every night, and the loop stopped once the queue was empty.
    engine.build.assert_awaited_once()
    engine.init_variant.assert_awaited_once()
    assert queue.empty()
    added = [(c.args[0], c.args[1], c.args[2]) for c in engine.timeline.add.call_args_list]
    # Each site at its own evening twilight, from the start of its night, in time order.
    assert added == [(0, Site.GS, 0), (0, Site.GN, 0), (1, Site.GS, 0), (1, Site.GN, 0)]
    plans = [c[2] for c in engine.calls if c[0] == "plan"]
    # Each site's plan is charged in full at its morning twilight, before its next night.
    charges = [(c[1], c[2], c[3]) for c in engine.calls if c[0] == "charge"]
    assert charges == [
        (Site.GS, plans[0], None),
        (Site.GN, plans[1], None),
        (Site.GS, plans[2], None),
        (Site.GN, plans[3], None),
    ]
    # No proposal waits for anyone, and nothing is published until the run is over.
    engine.plan_archive.record_plan.assert_called_once()
    assert engine.proposal is None


@pytest.mark.asyncio
async def test_weather_changes_set_the_start_of_a_night_and_replan_during_it(_quiet_coordination):
    engine, queue = _run_engine()
    during = WeatherChange(site=Site.GS, time=_START + timedelta(hours=3), variant=MagicMock())
    before = WeatherChange(site=Site.GN, time=_START + timedelta(hours=20), variant=MagicMock())

    await _run(engine, queue, [during, before])

    added = [(c.args[0], c.args[1], c.args[2], type(c.args[3]).__name__) for c in engine.timeline.add.call_args_list]
    assert added == [
        (0, Site.GS, 0, "EveningTwilightEvent"),
        # During GS's night 0: GS alone is planned again from then on.
        (0, Site.GS, 10, "WeatherChangeEvent"),
        (0, Site.GN, 0, "EveningTwilightEvent"),
        (1, Site.GS, 0, "EveningTwilightEvent"),
        (1, Site.GN, 0, "EveningTwilightEvent"),
    ]
    steps = [c[:2] if c[0] != "charge" else (c[0], c[1], c[3]) for c in engine.calls]
    assert steps == [
        ("plan", 0),
        # The weather changes, GS's first plan is charged up to the change, then GS is planned.
        ("weather", Site.GS),
        ("charge", Site.GS, 10),
        ("plan", 0),
        ("plan", 0),
        ("charge", Site.GS, None),
        ("charge", Site.GN, None),
        # Before GN's night 1: nothing planned, the night starts with it.
        ("weather", Site.GN),
        ("plan", 1),
        ("plan", 1),
        ("charge", Site.GS, None),
        ("charge", Site.GN, None),
    ]
    history = {e.description.split(":")[0]: e.triggered_plan for e in engine.event_history.snapshot()}
    assert any(k.startswith("Weather change at GS") and v for k, v in history.items())
    assert any(k.startswith("Weather change at GN") and not v for k, v in history.items())


@pytest.mark.asyncio
async def test_a_failed_plan_ends_the_run(_quiet_coordination):
    engine, queue = _run_engine()
    event = OnDemandScheduleEvent(site=None, time=None, description="run", requested_by_user=True)
    await engine.prepare(event)
    engine.scp.run_rt.side_effect = RuntimeError("no plan")
    for e in simulation_run_events(engine.night_windows(), ()):
        await queue.add_schedule_event(e)

    with pytest.raises(RuntimeError, match="no plan"):
        await engine.run()


@pytest.mark.asyncio
async def test_run_needs_the_pipeline_built_first():
    engine, _ = _run_engine()
    with pytest.raises(RuntimeError, match="prepare"):
        await engine.run()
