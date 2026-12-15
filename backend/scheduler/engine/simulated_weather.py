# Copyright (c) 2016-2026 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
"""
Weather fed to a simulation run, instead of the current weather standing in for every night.

The changes come from weather CSV files in the format validation's and the SIM environment
service's (``Local_Night, Local_Time, raw_iq, raw_cc[, raw_wv], WindDir, WindSpeed``). Each one is
assigned to a night of the run, the same way when the UI previews them and when the engine
plans:

- at or before a night's start (and after the previous night's end): the conditions the
  night starts with. If several fall there, the latest wins.
- during a night: a weather change event, and a new plan for its site from that time on.
- anywhere else: ignored.
"""

import io
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, UTC
from enum import Enum
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import astropy.units as u
import pandas as pd
from astropy.coordinates import Angle
from astropy.time import Time
from lucupy import sky
from lucupy.minimodel import CloudCover, ImageQuality, NightIndex, Site, VariantSnapshot, WaterVapor

from definitions import ROOT_DIR

__all__ = [
    'WeatherChange',
    'WeatherChangeKind',
    'AssignedWeatherChange',
    'NightWeather',
    'NightWindow',
    'read_weather_csv',
    'bundled_weather_csv',
    'align_to_first_night',
    'run_night_windows',
    'assign_weather_changes',
    'weather_by_night',
]

_DATA_DIR = Path(ROOT_DIR) / 'scheduler' / 'services' / 'environment' / 'data' / 'simulation'

_NIGHT_COL = 'Local_Night'
_TIME_COL = 'Local_Time'
_IQ_COL = 'raw_iq'
_CC_COL = 'raw_cc'
_WV_COL = 'raw_wv'
_WIND_DIR_COL = 'WindDir'
_WIND_SPEED_COL = 'WindSpeed'


@dataclass(frozen=True)
class WeatherChange:
    """
    The weather at a site from a given time on.

    Attributes:
        site (Site): Where.
        time (datetime): When, timezone aware.
        variant (VariantSnapshot): The conditions from then on.
        local_night (Optional[date]): The night the file says it belongs to, if read from one.
            Only used to align a file to the run's nights.
    """

    site: Site
    time: datetime
    variant: VariantSnapshot
    local_night: Optional[date] = None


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


@dataclass(frozen=True)
class NightWeather:
    """The weather of one night at one site."""

    # None: the night starts with the current weather.
    initial: Optional[VariantSnapshot]
    # In time order: each one is a new plan for the site.
    changes: Tuple[WeatherChange, ...]


def read_weather_csv(text: str, site: Site) -> List[WeatherChange]:
    """
    Read a site's weather changes from a weather CSV, as the SIM environment service does.

    Raises:
        ValueError: the CSV is not in the expected format.
    """
    try:
        df = pd.read_csv(io.StringIO(text), skipinitialspace=True)
        missing = {_TIME_COL, _IQ_COL, _CC_COL, _WIND_DIR_COL, _WIND_SPEED_COL} - set(df.columns)
        if missing:
            raise ValueError(f'missing columns {", ".join(sorted(missing))}')
        changes = []
        for _, row in df.iterrows():
            time = pd.to_datetime(row[_TIME_COL]).to_pydatetime()
            if time.tzinfo is None:
                raise ValueError(f'{row[_TIME_COL]} has no UTC offset')
            raw_wv = row.get(_WV_COL)
            variant = VariantSnapshot(
                iq=ImageQuality(float(row[_IQ_COL])),
                cc=CloudCover(float(row[_CC_COL])),
                # Not every file has water vapor: assume the worst (WV ANY), as the SIM service does.
                wv=WaterVapor(1.0 if raw_wv is None or pd.isna(raw_wv) else float(raw_wv)),
                wind_dir=Angle(float(row[_WIND_DIR_COL]), unit=u.deg),
                wind_spd=float(row[_WIND_SPEED_COL]) * (u.m / u.s),
            )
            local_night = pd.to_datetime(row[_NIGHT_COL]).date() if _NIGHT_COL in df.columns else None
            changes.append(WeatherChange(site=site, time=time, variant=variant, local_night=local_night))
        return changes
    except ValueError as e:
        raise ValueError(f'{site.name} weather CSV: {e}') from e
    except Exception as e:
        raise ValueError(f'{site.name} weather CSV could not be read: {e}') from e


def bundled_weather_csv(site: Site) -> str:
    """The simulation weather file shipped with the server for a site."""
    return (_DATA_DIR / f'{site.name.lower()}_weather_data.csv').read_text()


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


def weather_by_night(assigned: Iterable[AssignedWeatherChange]) -> Mapping[Tuple[Site, NightIndex], NightWeather]:
    """The weather of each (site, night) that has any, for the engine."""
    initial: Dict[Tuple[Site, NightIndex], VariantSnapshot] = {}
    during: Dict[Tuple[Site, NightIndex], List[WeatherChange]] = {}
    for a in assigned:
        key = (a.change.site, a.night_idx)
        if a.kind is WeatherChangeKind.START_OF_NIGHT:
            initial[key] = a.change.variant
        elif a.kind is WeatherChangeKind.NEW_PLAN:
            during.setdefault(key, []).append(a.change)
    return {
        key: NightWeather(initial=initial.get(key), changes=tuple(sorted(during.get(key, []), key=lambda c: c.time)))
        for key in set(initial) | set(during)
    }
