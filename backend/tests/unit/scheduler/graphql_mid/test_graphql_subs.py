import pytest
from lucupy.minimodel import ALL_SITES, Site


RUN_SCHEDULE_SUB = """
subscription RunSchedule {
  runSchedule(newScheduleInput: {startTime: "2018-10-21 08:00:00",
                                 endTime: "2018-10-24 08:00:00"
                                 sites: "GN",
                                 mode: VALIDATION,
                                 semesterVisibility: false,
                                 numNightsToSchedule: 1}) {
    __typename
    ... on NewNightPlans {
      nightPlans {
        nightTimeline {
          nightIndex
          timeEntriesBySite {
            site
            timeLosses
            timeEntries {
              event
              plan {
                startTime
                endTime
                nightConditions {
                  iq
                  cc
                }
                visits {
                  obsId
                }
                nightStats {
                  planScore
                  timeLoss
                }
              }
            }
          }
        }
      }
      plansSummary{
        metricsPerBand
        summary
      }
    }
    ... on NightPlansError {
      error
    }
  }
}
"""


@pytest.mark.skip(reason="Body is commented out; re-enable once the runSchedule end-to-end test is restored.")
@pytest.mark.asyncio
async def test_schedule_sub(visibility_calculator_fixture, set_observatory_properties, scheduler_schema):
    # sub_response = await scheduler_schema.subscribe(RUN_SCHEDULE_SUB)

    # async for result in sub_response:
    #    # Check return without errors
    #    assert not result.errors, 'Subscription returned with errors'
    #    # Check the correct number of nights.
    #    n_nights = len(result.data["runSchedule"]["nightPlans"]["nightTimeline"])
    #    assert n_nights == 1, f'Number of nights must be 1, but got {n_nights}'
    #    # Check plan summary is being calculated.
    #    assert result.data["runSchedule"]["plansSummary"] is not None, 'Plans summary is not being calculated'
    #    # Check plan summary does not bring empty values
    #    print(result.data["runSchedule"]["nightPlans"]["nightTimeline"])
    #    print(result.data["runSchedule"]["plansSummary"]['summary'])
    #    assert any(v[0] != '0%' for v in result.data["runSchedule"]["plansSummary"]['summary'].values()), 'Plan summary is calculating empty programs'

    #    # Check that only one site is returned
    #    timeline = result.data["runSchedule"]["nightPlans"]["nightTimeline"]
    #    assert any(len(night["timeEntriesBySite"]) == 1 for night in timeline), 'More than one site is returned'

    #    night = timeline[0]["timeEntriesBySite"][0]["timeEntries"][0]
    #    assert night["plan"]["nightConditions"] is not None, "Plan has missing weather conditions"
    #    assert night["plan"]["nightStats"] is not None, "Night stats were not calculated"
    #    assert night["plan"]["nightStats"]["planScore"] > 0, "Plan score is zero or negative value"

    #    break
    pass


def _run_schedule_sub(extra_input: str = "", mode: str = "VALIDATION", sites: str = "GN") -> str:
    return f"""
        subscription RunSchedule {{
            runSchedule(newScheduleInput: {{startTime: "2018-10-21 08:00:00",
                                            endTime: "2018-10-24 08:00:00"
                                            sites: "{sites}",
                                            mode: {mode},
                                            semesterVisibility: false,
                                            numNightsToSchedule: 1
                                            {extra_input}}}) {{
                __typename
                ... on NightPlansError {{ error }}
            }}
        }}
    """


async def _first_result(schema, query: str, variables=None):
    """The first result of a subscription, or the result holding its errors."""
    import asyncio

    sub = await schema.subscribe(query, variable_values=variables)
    if not hasattr(sub, "__anext__"):
        # Rejected before it started (invalid input): a single result with the errors.
        return sub
    try:
        return await asyncio.wait_for(sub.__anext__(), timeout=5)
    finally:
        await sub.aclose()


def _fake_plans():
    from unittest.mock import MagicMock

    from scheduler.graphql_mid.types import NewNightPlans

    return NewNightPlans(night_plans=MagicMock(), plans_summary=MagicMock())


def _simulation_run(*results):
    """Stands in for run_simulation_plan: a run sending ``results`` (default: one plan) in turn."""
    from unittest.mock import MagicMock

    sent = results or (_fake_plans(),)

    async def run(*_args, **_kwargs):
        for result in sent:
            yield result

    return MagicMock(side_effect=run)


async def _all_results(schema, query: str):
    """Every result of a subscription, until it ends."""
    import asyncio

    sub = await schema.subscribe(query)
    results = []
    try:
        while True:
            results.append(await asyncio.wait_for(sub.__anext__(), timeout=5))
    except StopAsyncIteration:
        return results
    finally:
        await sub.aclose()


@pytest.mark.asyncio
async def test_run_schedule_sends_the_plans_to_its_subscriber(set_observatory_properties, scheduler_schema):
    """The subscriber gets the computed plans themselves, not the raw asyncio.to_thread coroutine."""
    from unittest.mock import patch

    with patch("scheduler.graphql_mid.schema.sync_schedule", return_value=_fake_plans()) as run:
        result = await _first_result(scheduler_schema, _run_schedule_sub())

    assert result.errors is None
    assert result.data["runSchedule"]["__typename"] == "NewNightPlans"
    params = run.call_args.args[0]
    assert params.num_nights_to_schedule == 1
    # No program list means every program, not an empty filter.
    assert params.programs_list is None


@pytest.mark.asyncio
async def test_a_simulation_run_uses_the_operation_pipeline(set_observatory_properties, scheduler_schema):
    """A SIMULATION run is computed for its subscriber alone by a private EngineRT (the operation
    pipeline), not by the batch Engine, and without the operation process: none exists here."""
    from unittest.mock import patch

    from scheduler.core.builder.modes import SchedulerModes

    with (
        patch("scheduler.core.builder.modes.app_mode", SchedulerModes.SIMULATION),
        patch("scheduler.graphql_mid.schema.sync_schedule") as batch,
        patch("scheduler.graphql_mid.schema.run_simulation_plan", new=_simulation_run()) as rt,
    ):
        result = await _first_result(scheduler_schema, _run_schedule_sub(mode="SIMULATION", sites="ALL_SITES"))

    assert result.errors is None
    assert result.data["runSchedule"]["__typename"] == "NewNightPlans"
    batch.assert_not_called()
    params = rt.call_args.args[0]
    assert params.mode is SchedulerModes.SIMULATION
    assert params.num_nights_to_schedule == 1
    assert params.sites == ALL_SITES


@pytest.mark.asyncio
async def test_a_simulation_run_sends_every_plan_as_it_comes(set_observatory_properties, scheduler_schema):
    """Each plan of the night goes to the subscriber as the engine computes it, a failed one
    included, then all the nights' plans, and the subscription ends."""
    from unittest.mock import patch

    from scheduler.core.builder.modes import SchedulerModes
    from scheduler.graphql_mid.types import NightPlansError

    sent = (_fake_plans(), NightPlansError(error="no plan"), _fake_plans())
    with (
        patch("scheduler.core.builder.modes.app_mode", SchedulerModes.SIMULATION),
        patch("scheduler.graphql_mid.schema.run_simulation_plan", new=_simulation_run(*sent)),
    ):
        results = await _all_results(scheduler_schema, _run_schedule_sub(mode="SIMULATION", sites="ALL_SITES"))

    assert [r.data["runSchedule"]["__typename"] for r in results] == [
        "NewNightPlans",
        "NightPlansError",
        "NewNightPlans",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("nights, accepted", [(3, True), (4, False), (0, False)])
async def test_a_simulation_run_plans_the_nights_its_range_holds(
    set_observatory_properties, scheduler_schema, nights, accepted
):
    """A simulation run plans as many nights as asked, but no more than its visibility range
    (here 3 days) holds: more is refused, not cut short."""
    from unittest.mock import patch

    from scheduler.core.builder.modes import SchedulerModes

    query = _run_schedule_sub(mode="SIMULATION", sites="ALL_SITES").replace(
        "numNightsToSchedule: 1", f"numNightsToSchedule: {nights}"
    )
    with (
        patch("scheduler.core.builder.modes.app_mode", SchedulerModes.SIMULATION),
        patch("scheduler.graphql_mid.schema.run_simulation_plan", new=_simulation_run()) as rt,
    ):
        result = await _first_result(scheduler_schema, query)

    if accepted:
        assert result.data["runSchedule"]["__typename"] == "NewNightPlans"
        assert rt.call_args.args[0].num_nights_to_schedule == nights
    else:
        assert result.data["runSchedule"]["__typename"] == "NightPlansError"
        rt.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("sites", ["GN", "GS"])
async def test_a_simulation_run_plans_both_sites(set_observatory_properties, scheduler_schema, sites):
    """As in operation, a simulation plan always covers both sites, so a one-site run is refused."""
    from unittest.mock import patch

    from scheduler.core.builder.modes import SchedulerModes

    with (
        patch("scheduler.core.builder.modes.app_mode", SchedulerModes.SIMULATION),
        patch("scheduler.graphql_mid.schema.run_simulation_plan", new=_simulation_run()) as rt,
    ):
        result = await _first_result(scheduler_schema, _run_schedule_sub(mode="SIMULATION", sites=sites))

    assert result.data["runSchedule"]["__typename"] == "NightPlansError"
    assert "both sites" in result.data["runSchedule"]["error"]
    rt.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "server_mode, run_mode",
    [
        ("VALIDATION", "SIMULATION"),
        ("VALIDATION", "OPERATION"),
        ("SIMULATION", "VALIDATION"),
        ("SIMULATION", "OPERATION"),
        ("OPERATION", "OPERATION"),
        ("OPERATION", "VALIDATION"),
        ("OPERATION", "SIMULATION"),
    ],
)
async def test_a_server_refuses_runs_of_another_mode(
    set_observatory_properties, scheduler_schema, server_mode, run_mode
):
    """A server only runs plans of its own mode; an OPERATION server runs none, its plans come
    from the operation process."""
    from unittest.mock import patch

    from scheduler.core.builder.modes import SchedulerModes

    with (
        patch("scheduler.core.builder.modes.app_mode", SchedulerModes[server_mode]),
        patch("scheduler.graphql_mid.schema.sync_schedule") as run,
    ):
        result = await _first_result(scheduler_schema, _run_schedule_sub(mode=run_mode))

    assert result.errors is None
    assert result.data["runSchedule"]["__typename"] == "NightPlansError"
    assert f"runs in {server_mode} mode" in result.data["runSchedule"]["error"]
    run.assert_not_called()


@pytest.mark.asyncio
async def test_run_schedule_passes_every_input(set_observatory_properties, scheduler_schema):
    from unittest.mock import patch

    extra = """, thesisFactor: 2.1, power: 3, metPower: 2.334, visPower: 3.222, whaPower: 2.0,
                 programs: ["GN-2018B-Q-101"]"""
    with patch("scheduler.graphql_mid.schema.sync_schedule", return_value=_fake_plans()) as run:
        result = await _first_result(scheduler_schema, _run_schedule_sub(extra))

    assert result.errors is None
    params = run.call_args.args[0]
    assert params.programs_list == ["GN-2018B-Q-101"]
    assert params.ranker_parameters.thesis_factor == 2.1
    assert params.ranker_parameters.power == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("ranker", ["DEFAULT", "ADDITIVE"])
async def test_run_schedule_accepts_a_ranker(set_observatory_properties, scheduler_schema, ranker):
    """The Validation UI picks the Ranker per run, so the enum has to reach the input."""
    from unittest.mock import patch

    with patch("scheduler.graphql_mid.schema.sync_schedule", return_value=_fake_plans()) as run:
        result = await _first_result(scheduler_schema, _run_schedule_sub(f", ranker: {ranker}"))

    assert result.errors is None
    assert run.call_args.args[0].ranker.name == ranker


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_input", [", ranker: GREEDY", ", power: 3.2"])
async def test_run_schedule_rejects_invalid_input(set_observatory_properties, scheduler_schema, bad_input):
    from unittest.mock import patch

    with patch("scheduler.graphql_mid.schema.sync_schedule") as run:
        result = await _first_result(scheduler_schema, _run_schedule_sub(bad_input))

    assert result.errors
    run.assert_not_called()


@pytest.mark.asyncio
async def test_run_schedule_failure_sends_night_plans_error(set_observatory_properties, scheduler_schema):
    from unittest.mock import patch

    with patch("scheduler.graphql_mid.schema.sync_schedule", side_effect=RuntimeError("collector blew up")):
        result = await _first_result(scheduler_schema, _run_schedule_sub())

    assert result.errors is None
    assert result.data["runSchedule"]["__typename"] == "NightPlansError"
    assert "collector blew up" in result.data["runSchedule"]["error"]


@pytest.mark.asyncio
async def test_concurrent_runs_only_reach_their_own_subscriber(set_observatory_properties, scheduler_schema):
    """Two users running at once each get their own plans, with nothing to tell the runs apart but the
    subscription they came on."""
    import asyncio
    import threading
    from unittest.mock import patch

    from scheduler.graphql_mid.types import NightPlansError

    release_first = threading.Event()

    def fake_schedule(params):
        # The first run (one night) finishes only after the second (two nights) has.
        if params.num_nights_to_schedule == 1:
            release_first.wait(timeout=5)
            return _fake_plans()
        release_first.set()
        return NightPlansError(error="second run")

    query = """
        subscription RunSchedule($nights: Int!) {
            runSchedule(newScheduleInput: {startTime: "2018-10-21 08:00:00",
                                           endTime: "2018-10-24 08:00:00"
                                           sites: "GN",
                                           mode: VALIDATION,
                                           semesterVisibility: false,
                                           numNightsToSchedule: $nights}) {
                __typename
                ... on NightPlansError { error }
            }
        }
    """
    with patch("scheduler.graphql_mid.schema.sync_schedule", side_effect=fake_schedule) as run:
        first = await scheduler_schema.subscribe(query, variable_values={"nights": 1})
        second = await scheduler_schema.subscribe(query, variable_values={"nights": 2})
        try:
            got = await asyncio.wait_for(asyncio.gather(first.__anext__(), second.__anext__()), timeout=5)
        finally:
            await first.aclose()
            await second.aclose()

    assert all(r.errors is None for r in got)
    assert run.call_count == 2
    assert got[0].data["runSchedule"]["__typename"] == "NewNightPlans"
    assert got[1].data["runSchedule"] == {"__typename": "NightPlansError", "error": "second run"}


@pytest.mark.asyncio
async def test_a_simulation_run_gets_its_weather_changes(set_observatory_properties, scheduler_schema):
    from unittest.mock import patch

    from scheduler.core.builder.modes import SchedulerModes

    weather = """, weatherChanges: [
        {site: GS, time: "2018-10-22T02:30:00-03:00", iq: 0.7, cc: 0.5, windDirection: 270, windSpeed: 5},
        {site: GN, time: "2018-10-21T23:30:00-10:00", iq: 0.2, cc: 0.8, wv: 0.5}
    ]"""
    query = _run_schedule_sub(weather, mode="SIMULATION", sites="ALL_SITES")
    with (
        patch("scheduler.core.builder.modes.app_mode", SchedulerModes.SIMULATION),
        patch("scheduler.graphql_mid.schema.run_simulation_plan", new=_simulation_run()) as rt,
    ):
        result = await _first_result(scheduler_schema, query)

    assert result.data["runSchedule"]["__typename"] == "NewNightPlans", result
    gs, gn = rt.call_args.kwargs["weather_changes"]
    assert (gs.site, gs.time.utcoffset().total_seconds(), gs.variant.iq.value, gs.variant.wv.value) == (
        Site.GS,
        -3 * 3600,
        0.7,
        1.0,  # No WV given: WV ANY.
    )
    assert (gn.site, gn.variant.cc.value, gn.variant.wv.value) == (Site.GN, 0.8, 0.5)


@pytest.mark.asyncio
async def test_only_a_simulation_run_takes_weather_changes(set_observatory_properties, scheduler_schema):
    weather = ', weatherChanges: [{site: GN, time: "2018-10-21T23:30:00-10:00", iq: 0.2, cc: 0.8}]'
    result = await _first_result(scheduler_schema, _run_schedule_sub(weather))
    assert result.data["runSchedule"]["__typename"] == "NightPlansError"
    assert "weather changes" in result.data["runSchedule"]["error"]
