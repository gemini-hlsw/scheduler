# Copyright (c) 2016-2026 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
"""The events a simulation run queues."""

from datetime import datetime, timedelta, UTC
from unittest.mock import MagicMock

from lucupy.minimodel import Site

from scheduler.services.environment import NightWindow, WeatherChange
from scheduler.engine.simulation_events import simulation_night_events

_T = datetime(2026, 12, 2, 0, 0, tzinfo=UTC)


def _kinds(events):
    return [(type(e).__name__, e.site, e.time - _T) for e in events]


def test_every_night_of_every_site_starts_and_ends_then_the_night_ends():
    windows = [
        NightWindow(0, Site.GN, _T + timedelta(hours=5), _T + timedelta(hours=15)),
        NightWindow(0, Site.GS, _T - timedelta(hours=1), _T + timedelta(hours=9)),
    ]

    events = simulation_night_events(windows, ())

    assert _kinds(events) == [
        ("EveningTwilightEvent", Site.GS, timedelta(hours=-1)),
        ("EveningTwilightEvent", Site.GN, timedelta(hours=5)),
        ("MorningTwilightEvent", Site.GS, timedelta(hours=9)),
        ("MorningTwilightEvent", Site.GN, timedelta(hours=15)),
        ("EndOfNightEvent", None, timedelta(hours=15)),
    ]
    assert events[0].description == "Evening 12° Twilight at GS (night 1)"


def test_a_weather_change_at_the_start_of_a_night_comes_before_it():
    window = NightWindow(0, Site.GN, _T, _T + timedelta(hours=10))
    variant = MagicMock()
    change = WeatherChange(site=Site.GN, time=_T, variant=variant)

    events = simulation_night_events([window], [change])

    assert [type(e).__name__ for e in events] == [
        "WeatherChangeEvent",
        "EveningTwilightEvent",
        "MorningTwilightEvent",
        "EndOfNightEvent",
    ]
    assert events[0].variant_change is variant
    assert events[0].description.startswith("Weather change at GN, ")
