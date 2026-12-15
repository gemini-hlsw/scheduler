# Copyright (c) 2016-2026 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
"""simulationWeatherChanges previews what a simulation run will do with each weather change."""

import pytest

_QUERY = """
query Preview($gn: String, $server: Boolean!, $align: Boolean!) {
  simulationWeatherChanges(startTime: "2026-12-16T08:00:00", numNights: 2,
                           useServerFiles: $server, gnCsv: $gn, alignToRun: $align) {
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
    result = await scheduler_schema.execute(_QUERY, variable_values={"gn": _GN_CSV, "server": False, "align": False})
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


@pytest.mark.asyncio
async def test_the_server_files_can_be_aligned_to_the_run(scheduler_schema):
    result = await scheduler_schema.execute(_QUERY, variable_values={"gn": None, "server": True, "align": True})
    assert result.errors is None, result.errors
    rows = result.data["simulationWeatherChanges"]
    assert {r["site"] for r in rows} == {"GN", "GS"}
    # The files' first night is the run's first.
    assert any(r["nightIndex"] == 0 for r in rows)
