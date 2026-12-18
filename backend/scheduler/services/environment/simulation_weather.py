# Copyright (c) 2016-2026 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
"""
Weather fed to a simulation run, instead of the current weather standing in for every night.

The changes come from weather data CSV files (FileBasedEnvService.read_weather_csv), or from the
SIM environment service's own data (SimEnvService.weather_changes). Each one is assigned to a
night of the run, the same way when the UI previews them and when the engine plans:

- at or before a night's start (and after the previous night's end): the conditions the
  night starts with. If several fall there, the latest wins.
- during a night: a weather change event, and a new plan for its site from that time on.
- anywhere else: ignored.
"""

from dataclasses import dataclass, replace
from datetime import datetime, timedelta, UTC
from enum import Enum
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from astropy.time import Time
from lucupy import sky
from lucupy.minimodel import NightIndex, Site

from .env_service import WeatherChange

__all__ = [
    'WeatherChangeKind',
    'AssignedWeatherChange',
    'NightWindow',
    'align_to_first_night',
    'run_night_windows',
    'assign_weather_changes',
]


class WeatherChangeKind(Enum):
    # The conditions the night starts with.
    START_OF_NIGHT = 'start_of_night'
    # A weather change event during the night: a new plan for its site.
    NEW_PLAN = 'new_plan'
    # Not used: outside the run's nights, or replaced by a later start-of-night change.
    IGNORED = 'ignored'


@dataclass(frozen=True)
class AssignedWeatherChange:
    """A weather change and what the run does with it."""

    change: WeatherChange
    kind: WeatherChangeKind
    night_idx: Optional[NightIndex] = None
    note: str = ''


@dataclass(frozen=True)
class NightWindow:
    """When a night of the run is planned at a site, in UTC."""

    night_idx: NightIndex
    site: Site
    start: datetime
    end: datetime


def run_night_windows(start: datetime, night_indices: Iterable[int], sites: Iterable[Site]) -> List[NightWindow]:
    """
    The 12° twilights of each night of a run, as the Collector computes them: night i is the
    night of ``start + i days``. For the preview: the engine reads them from its Collector.
    """
    windows = []
    for site in sites:
        for night_idx in sorted(night_indices):
            anchor = Time(start + timedelta(days=int(night_idx)))
            eve, morn = sky.night_events(anchor, site.location, site.timezone)[3:5]
            windows.append(
                NightWindow(
                    night_idx=NightIndex(night_idx),
                    site=site,
                    start=eve.utc.to_datetime(timezone=UTC),
                    end=morn.utc.to_datetime(timezone=UTC),
                )
            )
    return windows


def align_to_first_night(changes: Sequence[WeatherChange], windows: Sequence[NightWindow]) -> List[WeatherChange]:
    """
    Move a file's changes by whole days, so its first night falls on the run's first night and
    every change keeps its local time and its night relative to the first. For a file whose dates
    are not the run's (e.g. a typical season's weather).
    """
    nights = [c.local_night for c in changes if c.local_night is not None]
    first_window = min(windows, key=lambda w: (w.night_idx, w.start), default=None)
    if not nights or first_window is None:
        return list(changes)
    run_night = first_window.start.astimezone(first_window.site.timezone).date()
    shift = timedelta(days=(run_night - min(nights)).days)
    return [
        replace(c, time=c.time + shift, local_night=c.local_night + shift if c.local_night is not None else None)
        for c in changes
    ]


def assign_weather_changes(
    changes: Iterable[WeatherChange], windows: Sequence[NightWindow]
) -> List[AssignedWeatherChange]:
    """
    What the run does with each change, in time order (see the module docstring).

    The start-of-night window of a night runs from the previous night's end (for the first
    night, one day before its end) to its start.
    """
    by_site: Dict[Site, List[NightWindow]] = {}
    for window in windows:
        by_site.setdefault(window.site, []).append(window)
    for site_windows in by_site.values():
        site_windows.sort(key=lambda w: w.start)

    assigned: List[AssignedWeatherChange] = []
    # The start-of-night change of each (site, night) so far: a later one replaces it.
    starts: Dict[Tuple[Site, NightIndex], int] = {}
    for change in sorted(changes, key=lambda c: (c.time, c.site.name)):
        result = AssignedWeatherChange(change, WeatherChangeKind.IGNORED, note='Outside the nights of the run.')
        site_windows = by_site.get(change.site, [])
        if not site_windows:
            result = replace(result, note=f'{change.site.name} is not planned.')
        for i, window in enumerate(site_windows):
            previous_end = site_windows[i - 1].end if i > 0 else window.end - timedelta(days=1)
            if previous_end < change.time <= window.start:
                key = (change.site, window.night_idx)
                if key in starts:
                    earlier = assigned[starts[key]]
                    assigned[starts[key]] = replace(
                        earlier, kind=WeatherChangeKind.IGNORED, note='Replaced by a later change before the night.'
                    )
                starts[key] = len(assigned)
                result = AssignedWeatherChange(
                    change, WeatherChangeKind.START_OF_NIGHT, window.night_idx, 'The night starts with it.'
                )
                break
            if window.start < change.time < window.end:
                result = AssignedWeatherChange(
                    change, WeatherChangeKind.NEW_PLAN, window.night_idx, 'Weather change event: new plan.'
                )
                break
        assigned.append(result)
    return assigned
