# Copyright (c) 2016-2026 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
"""
The events a simulation run feeds its engine for a night: the ones the operation process gets
from its night tracker and weather service, made ahead of time.
"""

from typing import Dict, List, Sequence

from lucupy.minimodel import NightIndex

from scheduler.core.events.queue.events import (
    EndOfNightEvent,
    EveningTwilightEvent,
    Event,
    MorningTwilightEvent,
    WeatherChangeEvent,
)

from scheduler.services.environment import NightWindow, WeatherChange

__all__ = ['simulation_night_events', 'weather_change_event']


def weather_change_event(change: WeatherChange) -> WeatherChangeEvent:
    """The weather change event of a change, e.g. 'Weather change at GN, 2026-03-02 21:30: IQ -> IQ70, ...'."""
    variant = change.variant
    local_time = change.time.astimezone(change.site.timezone).strftime('%Y-%m-%d %H:%M')
    return WeatherChangeEvent(
        site=change.site,
        time=change.time,
        description=(
            f'Weather change at {change.site.name}, {local_time}: '
            f'IQ -> {variant.iq}, CC -> {variant.cc}, WV -> {variant.wv}'
        ),
        variant_change=variant,
    )


def _order(event: Event) -> int:
    """
    At the same time: a night starts after anything else happening then, so a weather change at
    its start is in place when it is planned, and the end of the night comes last.
    """
    if isinstance(event, EveningTwilightEvent):
        return 1
    if isinstance(event, EndOfNightEvent):
        return 2
    return 0


def simulation_night_events(windows: Sequence[NightWindow], weather_changes: Sequence[WeatherChange]) -> List[Event]:
    """
    The events of a night of a simulation run (or of several), in the order its queue hands
    them out:

    - for every site's night, an evening twilight at its start (the site is planned) and a
      morning twilight at its end (what is left of the site's plan is charged);
    - an end of night once every site's night is over;
    - a weather change event for every change: one during a night plans its site again from
      then on, and one before a night sets the conditions the night starts with.

    Args:
        windows (Sequence[NightWindow]): every site's night, as the engine has it.
        weather_changes (Sequence[WeatherChange]): the changes of the night (those that
            assign_weather_changes gave it).

    Returns:
        List[Event]: the events, by time.
    """
    events: List[Event] = []
    by_night: Dict[NightIndex, List[NightWindow]] = {}
    for window in windows:
        by_night.setdefault(window.night_idx, []).append(window)
        night = window.night_idx + 1
        events.append(
            EveningTwilightEvent(
                site=window.site,
                time=window.start,
                description=f'Evening 12° Twilight at {window.site.name} (night {night})',
            )
        )
        events.append(
            MorningTwilightEvent(
                site=window.site,
                time=window.end,
                description=f'Morning 12° Twilight at {window.site.name} (night {night})',
            )
        )
    for night_idx, night_windows in by_night.items():
        events.append(
            EndOfNightEvent(
                site=None,
                time=max(w.end for w in night_windows),
                description=f'End of night {night_idx + 1}',
            )
        )
    events.extend(weather_change_event(change) for change in weather_changes)
    # sorted is stable: at the same time and order, the order above.
    return sorted(events, key=lambda e: (e.time, _order(e)))
