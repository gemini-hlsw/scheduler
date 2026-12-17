# Copyright (c) 2016-2026 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
"""Weather CSVs are read as the SIM environment service reads them, and each change is assigned to a night of the run."""

from datetime import date, datetime, timedelta, timezone, UTC
from pathlib import Path

import pytest
from lucupy.minimodel import ALL_SITES, Site

from definitions import ROOT_DIR
from scheduler.services.environment import (
    FileBasedEnvService,
    NightWindow,
    SimEnvService,
    WeatherChange,
    WeatherChangeKind,
    align_to_first_night,
    assign_weather_changes,
    run_night_windows,
)

read_weather_csv = FileBasedEnvService.read_weather_csv

_CSV = """Local_Night,Local_Time,raw_iq,raw_cc,WindDir,WindSpeed
2024-09-30 12:00:00-10:00, 2024-09-30 23:30:00-10:00, 0.20, 0.50, 180, 5.0
2024-10-01 12:00:00-10:00, 2024-10-02 03:30:00-10:00, 0.70, 0.80, 190, 6.0
"""

# Two nights at GN: 18:00 to 06:00 local (UTC-10), i.e. 04:00 to 16:00 UTC.
_N0 = NightWindow(0, Site.GN, datetime(2024, 10, 1, 4, tzinfo=UTC), datetime(2024, 10, 1, 16, tzinfo=UTC))
_N1 = NightWindow(1, Site.GN, datetime(2024, 10, 2, 4, tzinfo=UTC), datetime(2024, 10, 2, 16, tzinfo=UTC))
_HST = timezone(timedelta(hours=-10))


def _change(hour: int, day: int = 1, iq: float = 0.7) -> WeatherChange:
    variant = read_weather_csv(_CSV, Site.GN)[0].variant
    variant = type(variant)(
        iq=type(variant.iq)(iq), cc=variant.cc, wv=variant.wv, wind_dir=variant.wind_dir, wind_spd=variant.wind_spd
    )
    return WeatherChange(Site.GN, datetime(2024, 10, day, hour, tzinfo=UTC), variant)


def test_a_csv_is_read_as_the_sim_service_reads_it():
    first, second = read_weather_csv(_CSV, Site.GN)
    assert first.time == datetime(2024, 9, 30, 23, 30, tzinfo=_HST)
    assert first.local_night == date(2024, 9, 30)
    assert (first.variant.iq.value, first.variant.cc.value) == (0.2, 0.5)
    # No WV column: WV ANY.
    assert first.variant.wv.value == 1.0
    assert second.variant.cc.value == 0.8


@pytest.mark.parametrize("site", sorted(ALL_SITES, key=lambda s: s.name))
def test_the_sim_service_gives_its_own_data_as_an_uploaded_file_would_read(site):
    path = Path(ROOT_DIR) / "scheduler" / "services" / "environment" / "data" / "simulation"
    from_file = read_weather_csv((path / f"{site.name.lower()}_weather_data.csv").read_text(), site)

    from_service = SimEnvService().weather_changes(site)

    assert from_service
    assert [(c.time, c.local_night, c.variant) for c in from_service] == [
        (c.time, c.local_night, c.variant) for c in sorted(from_file, key=lambda c: c.time)
    ]


def test_a_bad_csv_says_what_is_wrong():
    with pytest.raises(ValueError, match="GS weather CSV: missing columns raw_cc"):
        read_weather_csv("Local_Time,raw_iq,WindDir,WindSpeed\n", Site.GS)


def test_each_change_is_assigned_to_a_night():
    changes = [
        _change(2),  # Before night 0 starts: its starting conditions.
        _change(10),  # During night 0: a new plan.
        _change(20),  # Between the nights: night 1's start.
        _change(22, iq=0.85),  # Later, still before night 1: replaces the previous one.
        _change(17, day=2),  # After the last night: ignored.
    ]
    assigned = assign_weather_changes(changes, [_N0, _N1])
    summary = [(a.kind, a.night_idx) for a in assigned]
    assert summary == [
        (WeatherChangeKind.START_OF_NIGHT, 0),
        (WeatherChangeKind.NEW_PLAN, 0),
        (WeatherChangeKind.IGNORED, 1),
        (WeatherChangeKind.START_OF_NIGHT, 1),
        (WeatherChangeKind.IGNORED, None),
    ]
    # The change kept for night 1 is the later one.
    assert assigned[3].change.variant.iq.value == 0.85


def test_several_changes_in_a_night_are_each_a_new_plan():
    assigned = assign_weather_changes([_change(12), _change(6), _change(9)], [_N0])
    assert [a.change.time.hour for a in assigned] == [6, 9, 12]
    assert all(a.kind is WeatherChangeKind.NEW_PLAN for a in assigned)


def test_a_file_can_be_aligned_to_the_run():
    changes = read_weather_csv(_CSV, Site.GN)
    windows = [NightWindow(0, Site.GN, datetime(2026, 12, 16, 4, tzinfo=UTC), datetime(2026, 12, 16, 16, tzinfo=UTC))]
    first, second = align_to_first_night(changes, windows)
    # The file's first night (Sep 30, local) becomes the run's (Dec 15, local), local times kept.
    assert first.local_night == date(2026, 12, 15)
    assert first.time == datetime(2026, 12, 15, 23, 30, tzinfo=_HST)
    assert second.time == datetime(2026, 12, 17, 3, 30, tzinfo=_HST)


def test_the_run_nights_are_the_collectors():
    (window,) = run_night_windows(datetime(2026, 12, 16, 8, tzinfo=UTC), [0], [Site.GS])
    # GS's 12° twilights of the night ending on Dec 16.
    assert window.start.date() == date(2026, 12, 16) and window.start.hour == 0
    assert window.end.hour == 8
