# Copyright (c) 2016-2026 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
"""
A simulation run is the operation engine core (MultiNightEngine) planning one night at a time, as in operation,
and a MultiNightManager starting it again for every night of the run.
"""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, UTC
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from lucupy.minimodel import ALL_SITES, Site

from scheduler.core.builder.modes import SchedulerModes
from scheduler.core.components.ranker import RankerParameters
from scheduler.core.events.queue import NightlyTimelineStore
from scheduler.core.events.queue.events import EveningTwilightEvent, OnDemandScheduleEvent
from scheduler.core.events.queue.scheduler_queue_client import MultiNightSchedulerQueue
from scheduler.engine.multi_night_engine import MultiNightEngine
from scheduler.engine.multi_night_manager import MultiNightManager
from scheduler.engine.params import BuildParameters, SchedulerParameters
from scheduler.services.environment import NightWindow, WeatherChange
from scheduler.engine.simulation_run import run_simulation_plan
from scheduler.shared_queue import plan_response_subscribers

_START = datetime(2026, 12, 2, 0, 0, tzinfo=UTC)
_END = datetime(2026, 12, 12, 0, 0, tzinfo=UTC)
_RUN = "scheduler.engine.simulation_run"
_ENGINE = "scheduler.engine.engineRT"
_MULTI_NIGHT = "scheduler.engine.multi_night_engine"


def _params(mode: SchedulerModes = SchedulerModes.SIMULATION, sites=ALL_SITES) -> SchedulerParameters:
    return SchedulerParameters(_START, _END, sites, mode, RankerParameters(), False, 1, ["p-1", "p-2"])


_GN_WINDOWS = [
    NightWindow(n, Site.GN, _START + timedelta(days=n, hours=5), _START + timedelta(days=n, hours=15)) for n in (0, 1)
]
_GS_WINDOWS = [
    NightWindow(n, Site.GS, _START + timedelta(days=n, hours=-1), _START + timedelta(days=n, hours=9)) for n in (0, 1)
]
_WINDOWS = _GS_WINDOWS + _GN_WINDOWS


async def _collect(run):
    return [result async for result in run]


def _fake_manager(*sent, final="all nights", fail=None):
    """A manager whose engine sends ``sent`` to its subscribers, then ends with ``final``."""
    manager_cls = MagicMock()

    async def run(event, weather_changes):
        engine = manager_cls.call_args.args[0]
        for result in sent:
            for q in plan_response_subscribers[engine.process_id]:
                q.put_nowait(result)
            await asyncio.sleep(0)
        if fail is not None:
            raise fail
        return final

    manager_cls.return_value.run = AsyncMock(side_effect=run)
    return manager_cls


@pytest.mark.asyncio
async def test_a_run_sends_each_plan_as_it_comes_then_every_night():
    manager_cls = _fake_manager("plan 1", "plan 2")
    with patch(f"{_RUN}.MultiNightManager", manager_cls), patch(f"{_RUN}.MultiNightEngine") as engine_cls:
        engine_cls.return_value.process_id = "simulation-run-abc"
        results = await _collect(run_simulation_plan(_params(), "abc", " by Ada", weather_source=MagicMock()))

    assert results == ["plan 1", "plan 2", "all nights"]
    kwargs = engine_cls.call_args.kwargs
    # The request's own build parameters, never the server's shared ones.
    assert kwargs["build_params"].visibility_start == _START
    assert kwargs["build_params"].visibility_end == _END
    assert kwargs["build_params"].program_list == ["p-1", "p-2"]
    # A timeline of its own, so it neither stitches onto nor replaces the process's plan.
    assert isinstance(kwargs["nightly_timeline_store"], NightlyTimelineStore)
    assert kwargs["process_id"] == "simulation-run-abc"
    # The manager drives the engine through the engine's own queue.
    engine, queue = manager_cls.call_args.args
    assert engine is engine_cls.return_value
    assert queue is kwargs["scheduler_queue"]
    event = manager_cls.return_value.run.call_args.args[0]
    assert isinstance(event, OnDemandScheduleEvent)
    assert event.requested_by_user
    assert "by Ada" in event.description
    # Nothing of the run is left behind for other subscribers.
    assert "simulation-run-abc" not in plan_response_subscribers


@pytest.mark.asyncio
async def test_a_run_that_fails_sends_its_plans_then_fails():
    manager_cls = _fake_manager("plan 1", fail=RuntimeError("no ODB"))
    with patch(f"{_RUN}.MultiNightManager", manager_cls), patch(f"{_RUN}.MultiNightEngine") as engine_cls:
        engine_cls.return_value.process_id = "simulation-run-abc"
        got = []
        with pytest.raises(RuntimeError, match="no ODB"):
            async for result in run_simulation_plan(_params(), "abc", weather_source=MagicMock()):
                got.append(result)

    assert got == ["plan 1"]


@pytest.mark.asyncio
async def test_closing_a_run_stops_it():
    manager_cls = MagicMock()
    cancelled = asyncio.Event()

    async def run(event, weather_changes):
        engine = manager_cls.call_args.args[0]
        for q in plan_response_subscribers[engine.process_id]:
            q.put_nowait("plan 1")
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    manager_cls.return_value.run = AsyncMock(side_effect=run)
    with patch(f"{_RUN}.MultiNightManager", manager_cls), patch(f"{_RUN}.MultiNightEngine") as engine_cls:
        engine_cls.return_value.process_id = "simulation-run-abc"
        stream = run_simulation_plan(_params(), "abc", weather_source=MagicMock())
        assert await stream.__anext__() == "plan 1"
        await stream.aclose()
        await asyncio.wait_for(cancelled.wait(), timeout=1)

    assert "simulation-run-abc" not in plan_response_subscribers


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [SchedulerModes.OPERATION, SchedulerModes.VALIDATION])
async def test_only_simulation_runs(mode):
    with pytest.raises(ValueError):
        await _collect(run_simulation_plan(_params(mode), "abc", weather_source=MagicMock()))


@pytest.mark.asyncio
@pytest.mark.parametrize("site", [Site.GN, Site.GS])
async def test_a_run_plans_both_sites(site):
    """As in operation: every plan covers both sites."""
    with patch(f"{_RUN}.MultiNightEngine") as engine_cls:
        with pytest.raises(ValueError, match="both sites"):
            await _collect(run_simulation_plan(_params(sites=frozenset({site})), "abc", weather_source=MagicMock()))
    engine_cls.assert_not_called()


def _engine(build_params=None, queue=None) -> MultiNightEngine:
    params = MagicMock()
    params.mode = SchedulerModes.SIMULATION
    return MultiNightEngine(
        params,
        scheduler_queue=queue,
        process_id="test-run",
        weather_source=MagicMock(),
        nightly_timeline_store=NightlyTimelineStore(),
        plan_archive=MagicMock(),
        build_params=build_params,
    )


@pytest.mark.asyncio
async def test_an_engine_given_build_parameters_ignores_the_shared_ones():
    own = BuildParameters(visibility_start=_START, program_list=["p-1"])
    with patch(f"{_ENGINE}.build_params_store") as store:
        store.get = AsyncMock(return_value=BuildParameters())
        assert await _engine(own)._build_params() is own
    store.get.assert_not_called()


@pytest.mark.asyncio
async def test_the_operation_process_reads_the_shared_build_parameters():
    shared = BuildParameters(program_list=["p-9"])
    with patch(f"{_ENGINE}.build_params_store") as store:
        store.get = AsyncMock(return_value=shared)
        assert await _engine()._build_params() is shared


@pytest.fixture
def _quiet_engine():
    """Neither the aggregator interlock nor the payload sent to the UI is what these tests are about."""
    with (
        patch(f"{_ENGINE}.coordination") as coord,
        patch(f"{_ENGINE}.StatCalculator"),
        patch(f"{_ENGINE}.SNightTimelines"),
        patch(f"{_ENGINE}.SRunSummary"),
        patch(f"{_ENGINE}.NewNightPlans", side_effect=lambda **k: MagicMock(name="NewNightPlans")),
        patch(f"{_MULTI_NIGHT}.StatCalculator"),
        patch(f"{_MULTI_NIGHT}.SNightTimelines"),
        patch(f"{_MULTI_NIGHT}.SRunSummary"),
        patch(f"{_MULTI_NIGHT}.NewNightPlans", side_effect=lambda **k: MagicMock(name="NewNightPlans")),
    ):
        coord.wait_until_aggregator_idle = AsyncMock()
        coord.signal_plan_in_progress = AsyncMock()
        coord.signal_plan_done = AsyncMock()
        yield


def _run_engine():
    """A multi-night engine, over a pipeline of two nights that is not real."""
    queue = MultiNightSchedulerQueue()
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

        def accounting_snapshot(plans, site):
            # The undo of the charge that follows, recorded when it runs.
            return lambda: engine.calls.append(("undo", site, plans))

        engine.scp.collector.accounting_snapshot.side_effect = accounting_snapshot

        def run_rt(start_timeslot, ongoing, night_idx, group_kept=frozenset()):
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

    engine.nightly_timeline_store = MagicMock(mutate=mutate, plan_published=AsyncMock())
    return engine, queue


async def _run(engine, queue, weather_changes=()):
    """Run the manager, recording each night the engine runs and what it sends its subscribers."""
    sent = asyncio.Queue()
    plan_response_subscribers[engine.process_id] = {sent}
    event = OnDemandScheduleEvent(site=None, time=None, description="run", requested_by_user=True)
    original_run = engine.run

    async def run():
        engine.calls.append(("night", engine.current_night))
        await original_run()

    engine.run = run
    try:
        result = await MultiNightManager(engine, queue).run(event, weather_changes)
    finally:
        plan_response_subscribers.pop(engine.process_id, None)
    received = []
    while not sent.empty():
        received.append(sent.get_nowait())
    return result, received


@pytest.mark.asyncio
async def test_every_night_is_simulated_in_turn_and_every_plan_is_sent(_quiet_engine):
    engine, queue = _run_engine()

    result, sent = await _run(engine, queue)

    # Built (and the ODB read) once for every night; each night run to its end, then the next.
    engine.build.assert_awaited_once()
    engine.init_variant.assert_awaited_once()
    assert queue.empty()
    added = [(c.args[0], c.args[1], c.args[2]) for c in engine.timeline.add.call_args_list]
    # Each site at its own evening twilight, from the start of its night.
    assert added == [(0, Site.GS, 0), (0, Site.GN, 0), (1, Site.GS, 0), (1, Site.GN, 0)]
    # Every plan is sent as soon as it is computed: one per evening twilight.
    assert len(sent) == 4
    assert [c[0] for c in engine.calls] == ["night", "plan", "plan", "charge", "charge"] * 2
    # Each site's plan is charged in full at its morning twilight, before its next night.
    plans = [c[2] for c in engine.calls if c[0] == "plan"]
    charges = [(c[1], c[2], c[3]) for c in engine.calls if c[0] == "charge"]
    assert charges == [
        (Site.GS, plans[0], None),
        (Site.GN, plans[1], None),
        (Site.GS, plans[2], None),
        (Site.GN, plans[3], None),
    ]
    # The run is archived once, at its end.
    engine.plan_archive.record_plan.assert_called_once()
    assert result is engine.plan_archive.record_plan.call_args.args[1]


@pytest.mark.asyncio
async def test_weather_changes_set_the_start_of_a_night_and_replan_during_it(_quiet_engine):
    engine, queue = _run_engine()
    during = WeatherChange(site=Site.GS, time=_START + timedelta(hours=3), variant=MagicMock())
    before = WeatherChange(site=Site.GN, time=_START + timedelta(hours=20), variant=MagicMock())
    ignored = WeatherChange(site=Site.GN, time=_START + timedelta(days=5), variant=MagicMock())

    _, sent = await _run(engine, queue, [during, before, ignored])

    added = [(c.args[0], c.args[1], c.args[2], type(c.args[3]).__name__) for c in engine.timeline.add.call_args_list]
    assert added == [
        (0, Site.GS, 0, "EveningTwilightEvent"),
        # During GS's night 0: GS alone is planned again from then on.
        (0, Site.GS, 10, "WeatherChangeEvent"),
        (0, Site.GN, 0, "EveningTwilightEvent"),
        (1, Site.GS, 0, "EveningTwilightEvent"),
        (1, Site.GN, 0, "EveningTwilightEvent"),
    ]
    assert len(sent) == 5
    steps = [c[:2] if c[0] != "charge" else (c[0], c[1], c[3]) for c in engine.calls]
    assert steps == [
        ("night", 0),
        ("plan", 0),
        # The weather changes, GS's first plan is charged up to the change, then GS is planned.
        ("weather", Site.GS),
        ("charge", Site.GS, 10),
        ("plan", 0),
        ("plan", 0),
        ("charge", Site.GS, None),
        ("charge", Site.GN, None),
        ("night", 1),
        # Before GN's night 1: nothing planned, the night starts with it.
        ("weather", Site.GN),
        ("plan", 1),
        ("plan", 1),
        ("charge", Site.GS, None),
        ("charge", Site.GN, None),
    ]
    history = [(e.description, e.triggered_plan) for e in engine.event_history.snapshot()]
    assert any(d.startswith("Weather change at GS") and t for d, t in history)
    assert any(d.startswith("Weather change at GN") and not t for d, t in history)
    # Outside the run's nights: never queued.
    assert sum(d.startswith("Weather change") for d, _ in history) == 2


@pytest.mark.asyncio
async def test_a_failed_plan_is_sent_and_the_night_goes_on(_quiet_engine):
    """As in operation: the client is told, and the next event plans again."""
    engine, queue = _run_engine()
    failed = []
    build = engine.build.side_effect

    async def build_with_a_failure():
        await build()
        run_rt = engine.scp.run_rt.side_effect

        def flaky(*args, **kwargs):
            if not failed:
                failed.append(True)
                raise RuntimeError("no plan")
            return run_rt(*args, **kwargs)

        engine.scp.run_rt.side_effect = flaky

    engine.build.side_effect = build_with_a_failure

    _, sent = await _run(engine, queue)

    assert type(sent[0]).__name__ == "NightPlansError"
    assert sent[0].error == "no plan"
    assert len(sent) == 4


def _fail_plan_number(engine, number, *, stitch=False):
    """Make the engine's plan of that number (1 for the first) fail, in the optimizer or after it."""
    build = engine.build.side_effect
    count = []

    async def build_with_a_failure():
        await build()
        run_rt = engine.scp.run_rt.side_effect

        def flaky(*args, **kwargs):
            count.append(True)
            plans = run_rt(*args, **kwargs)
            if len(count) == number:
                if not stitch:
                    raise RuntimeError("no plan")
                engine.timeline.add.side_effect = _fail_once(engine.timeline)
            return plans

        engine.scp.run_rt.side_effect = flaky

    engine.build.side_effect = build_with_a_failure


def _fail_once(timeline):
    def add(*args, **kwargs):
        timeline.add.side_effect = None
        raise RuntimeError("no stitch")

    return add


@pytest.mark.asyncio
@pytest.mark.parametrize("stitch", [False, True], ids=["optimizer fails", "stitching fails"])
async def test_a_failed_replan_undoes_its_charge_and_the_old_plan_stays_in_effect(_quiet_engine, stitch):
    """
    The weather replan of GS charges GS's first plan up to the change, then fails. The charge
    is undone and the first plan, still the one in the timeline, is charged once, in full, at
    the end of the night, never the plan that failed.
    """
    engine, queue = _run_engine()
    during = WeatherChange(site=Site.GS, time=_START + timedelta(hours=3), variant=MagicMock())
    _fail_plan_number(engine, 2, stitch=stitch)

    _, sent = await _run(engine, queue, [during])

    assert [type(r).__name__ for r in sent].count("NightPlansError") == 1
    plans = [c[2] for c in engine.calls if c[0] == "plan"]
    first_gs = plans[0]
    night_0 = engine.calls[: engine.calls.index(("night", 1))]
    steps = [c[:2] if c[0] not in ("charge", "undo") else (c[0], c[1], c[2] is first_gs) for c in night_0]
    assert steps == [
        ("night", 0),
        ("plan", 0),
        ("weather", Site.GS),
        ("charge", Site.GS, True),
        # The replan, computed (and recorded by the fake optimizer) before it fails.
        ("plan", 0),
        ("undo", Site.GS, True),
        ("plan", 0),
        ("charge", Site.GS, True),
        ("charge", Site.GN, False),
    ]
    end_of_night_gs = [c for c in night_0 if c[0] == "charge"][1]
    assert end_of_night_gs[3] is None


@pytest.mark.asyncio
async def test_a_plan_is_in_effect_only_once_it_is_in_the_timeline(_quiet_engine):
    engine, queue = _run_engine()
    await engine.prepare(OnDemandScheduleEvent(site=None, time=None, description="run"))
    plans = engine._plan({Site.GS: {0: 0}}, {}, 0, frozenset({Site.GS}))

    assert engine._plans_in_effect == {}
    engine._plan_took_effect(MagicMock(), MagicMock())
    assert engine._plans_in_effect == {Site.GS: plans}

    # Planned again: the charge is undone on failure, and the plan stays in effect.
    engine._plan({Site.GS: {0: 10}}, {}, 0, frozenset({Site.GS}))
    engine._plan_failed()
    assert engine._plans_in_effect == {Site.GS: plans}
    assert [c[0] for c in engine.calls] == ["plan", "charge", "plan", "undo"]


@pytest.mark.asyncio
async def test_run_needs_the_pipeline_built_first():
    engine, _ = _run_engine()
    with pytest.raises(RuntimeError, match="prepare"):
        await engine.run()
