import pytest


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


def _run_schedule_sub(extra_input: str = "") -> str:
    return f"""
        subscription RunSchedule {{
            runSchedule(newScheduleInput: {{startTime: "2018-10-21 08:00:00",
                                            endTime: "2018-10-24 08:00:00"
                                            sites: "GN",
                                            mode: VALIDATION,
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
