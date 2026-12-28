# Copyright (c) 2016-2026 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
"""
Operation delivers only the plan generated: an earlier plan was not necessarily executed. Simulation
delivers it stitched after the earlier ones.
"""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from lucupy.minimodel import NightIndex, ObservationID, Site

from scheduler.core.events.queue import NightlyTimeline
from scheduler.core.events.queue.events import OnDemandScheduleEvent
from scheduler.core.plans import Plan, Visit
from scheduler.engine.multi_night_engine import MultiNightEngine
from scheduler.engine.realtime_engine import RealTimeEngine

NIGHT = NightIndex(0)
START = datetime(2026, 10, 15, 5, 0, tzinfo=UTC)
SLOT = timedelta(minutes=1)
NIGHT_SLOTS = 600


def _plan(site: Site, *visits: tuple[str, int, int]) -> Plan:
    plan = Plan(START, START + NIGHT_SLOTS * SLOT, SLOT, site, 0, conditions=None)
    for label, start_slot, slots in visits:
        plan.visits.append(
            Visit(
                start_time=START + start_slot * SLOT,
                observation=SimpleNamespace(id=ObservationID(label), sequence=[0]),
                atom_start_idx=0,
                atom_end_idx=0,
                start_time_slot=start_slot,
                time_slots=slots,
                score=1.0,
                peak_score=1.0,
                step_start_idx=None,
                step_count=None,
                completion="1/1",
                atom_times=[slots],
            )
        )
    return plan


def _add(timeline: NightlyTimeline, slot: int, plan) -> None:
    event = OnDemandScheduleEvent(site=None, time=START + slot * SLOT, description=f"Plan at {slot}")
    timeline.add(NIGHT, Site.GN, slot, event, plan)


@pytest.fixture
def timeline() -> NightlyTimeline:
    timeline = NightlyTimeline()
    timeline.set_night_length(NIGHT, Site.GN, START, START + NIGHT_SLOTS * SLOT)
    _add(timeline, 0, _plan(Site.GN, ("A", 0, 100), ("B", 100, 100)))
    _add(timeline, 150, _plan(Site.GN, ("C", 150, 200)))
    return timeline


def _labels(entry) -> list[str]:
    return [v.observation.id.id for v in entry.plan_generated.visits]


def test_operation_delivers_only_the_plan_generated(timeline):
    delivered = RealTimeEngine._delivered_timeline(MagicMock(), timeline)

    (entry,) = delivered.stitched_timeline[NIGHT][Site.GN]
    assert _labels(entry) == ["C"]
    assert entry.event.description == "Plan at 150"
    assert (entry.timestats.observed, entry.timestats.scheduled) == (0, 200)
    # 600 slots of night, less the 150 before the plan and the 200 it schedules.
    assert entry.timestats.unscheduled == 250


def test_simulation_delivers_the_stitched_night(timeline):
    delivered = MultiNightEngine._delivered_timeline(MagicMock(), timeline)

    entries = delivered.stitched_timeline[NIGHT][Site.GN]
    assert len(entries) == 2
    assert _labels(entries[-1]) == ["A", "C"]
    assert entries[-1].timestats.observed == 100


def test_the_stored_timeline_stays_stitched(timeline):
    timeline.without_history()

    entries = timeline.stitched_timeline[NIGHT][Site.GN]
    assert len(entries) == 2
    assert _labels(entries[-1]) == ["A", "C"]
    # The view adjusts its own stats, not the recorded entry's.
    assert timeline.timeline[NIGHT][Site.GN][-1].timestats.unscheduled == 400


def test_an_entry_without_a_plan_does_not_hide_the_last_plan(timeline):
    _add(timeline, 300, None)

    (entry,) = timeline.without_history().stitched_timeline[NIGHT][Site.GN]
    assert _labels(entry) == ["C"]


def test_a_site_without_a_plan_is_left_out():
    timeline = NightlyTimeline()
    timeline.set_night_length(NIGHT, Site.GN, START, START + NIGHT_SLOTS * SLOT)
    _add(timeline, 0, None)

    assert timeline.without_history().stitched_timeline == {}
