# Copyright (c) 2016-2026 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
"""simulationWeatherChanges previews what a simulation run will do with each weather change."""

import pytest

_QUERY = """
query Preview($gn: String, $align: Boolean!) {
  simulationWeatherChanges(startTime: "2026-12-16T08:00:00", numNights: 2,
                           gnCsv: $gn, alignToRun: $align) {
    site time localNight iq cc wv windDirection windSpeed kind nightIndex note
  }
}
"""

# GN's night ending on Dec 16 2026 runs from about 18:37 to 05:58 local (UTC-10).
_GN_CSV = """Local_Night,Local_Time,raw_iq,raw_cc,WindDir,WindSpeed
2026-12-15 12:00:00-10:00, 2026-12-15 17:00:00-10:00, 0.85, 0.50, 180, 5.0
2026-12-15 12:00:00-10:00, 2026-12-15 23:30:00-10:00, 0.20, 0.70, 190, 6.0
2026-12-15 12:00:00-10:00, 2026-12-16 02:00:00-10:00, 0.70, 0.80, 200, 7.0
2026-12-20 12:00:00-10:00, 2026-12-20 23:00:00-10:00, 0.70, 0.80, 200, 7.0
"""


@pytest.mark.asyncio
async def test_the_preview_says_what_the_run_does_with_each_change(scheduler_schema):
    result = await scheduler_schema.execute(_QUERY, variable_values={"gn": _GN_CSV, "align": False})
    assert result.errors is None, result.errors
    rows = result.data["simulationWeatherChanges"]
    assert [(r["kind"], r["nightIndex"]) for r in rows] == [
        ("START_OF_NIGHT", 0),
        ("NEW_PLAN", 0),
        ("NEW_PLAN", 0),
        ("IGNORED", None),
    ]
    assert {r["site"] for r in rows} == {"GN"}
    assert (rows[1]["iq"], rows[1]["cc"], rows[1]["wv"], rows[1]["windSpeed"]) == (0.2, 0.7, 1.0, 6.0)


# The same nights in 2024: the CSV of a typical season, not of the run's dates.
_GN_CSV_2024 = _GN_CSV.replace("2026-12-", "2024-12-")


@pytest.mark.asyncio
async def test_a_csv_can_be_aligned_to_the_run(scheduler_schema):
    result = await scheduler_schema.execute(_QUERY, variable_values={"gn": _GN_CSV_2024, "align": True})
    assert result.errors is None, result.errors
    rows = result.data["simulationWeatherChanges"]
    # The CSV's first night is the run's first.
    assert [(r["kind"], r["nightIndex"]) for r in rows][:3] == [
        ("START_OF_NIGHT", 0),
        ("NEW_PLAN", 0),
        ("NEW_PLAN", 0),
    ]
    assert rows[0]["localNight"] == "2026-12-15"


@pytest.mark.asyncio
async def test_without_csvs_or_changes_there_is_no_weather(scheduler_schema):
    # The server's own weather files are never read.
    result = await scheduler_schema.execute(_QUERY, variable_values={"gn": None, "align": True})
    assert result.errors is None, result.errors
    assert result.data["simulationWeatherChanges"] == []


_CHANGES_QUERY = """
query Preview($changes: [SimWeatherChangeInput!]) {
  simulationWeatherChanges(startTime: "2026-12-16T08:00:00", numNights: 2, gnCsv: "not read",
                           alignToRun: true, changes: $changes) {
    site time iq cc wv windDirection windSpeed kind nightIndex
  }
}
"""


@pytest.mark.asyncio
async def test_the_preview_classifies_the_changes_given_instead_of_the_files(scheduler_schema):
    # The changes of an edited table: the CSVs and the alignment are left aside.
    changes = [
        {"site": "GN", "time": "2026-12-16T03:00:00+00:00", "iq": 0.85, "cc": 0.5, "wv": None},
        {"site": "GN", "time": "2026-12-16T09:30:00+00:00", "iq": 0.2, "cc": 0.7, "windSpeed": 6.0},
        {"site": "GS", "time": "2026-12-30T03:00:00+00:00", "iq": 0.7, "cc": 0.8},
    ]
    result = await scheduler_schema.execute(_CHANGES_QUERY, variable_values={"changes": changes})
    assert result.errors is None, result.errors
    rows = result.data["simulationWeatherChanges"]
    assert [(r["site"], r["kind"], r["nightIndex"]) for r in rows] == [
        ("GN", "START_OF_NIGHT", 0),
        ("GN", "NEW_PLAN", 0),
        ("GS", "IGNORED", None),
    ]
    assert (rows[0]["wv"], rows[1]["windSpeed"]) == (1.0, 6.0)


@pytest.mark.asyncio
async def test_an_empty_list_of_changes_reads_no_csv(scheduler_schema):
    result = await scheduler_schema.execute(_CHANGES_QUERY, variable_values={"changes": []})
    assert result.errors is None, result.errors
    assert result.data["simulationWeatherChanges"] == []
