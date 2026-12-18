# Copyright (c) 2016-2026 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
"""The scheduler queues: operation hands events out as they arrive, simulation by their time."""

from datetime import datetime, timedelta, UTC

import pytest

from scheduler.core.events.queue.events import OnDemandScheduleEvent
from scheduler.core.events.queue.scheduler_queue_client import (
    EventHandlingError,
    MultiNightSchedulerQueue,
    RealTimeSchedulerQueue,
    SchedulerQueue,
)

_T = datetime(2026, 12, 2, 0, 0, tzinfo=UTC)


def _event(hours, name):
    time = None if hours is None else _T + timedelta(hours=hours)
    return OnDemandScheduleEvent(site=None, time=time, description=name)


async def _drain(queue):
    out = []
    while not queue.empty():
        out.append((await queue.get()).description)
    return out


def test_the_common_queue_cannot_be_used_on_its_own():
    with pytest.raises(TypeError):
        SchedulerQueue()


@pytest.mark.asyncio
async def test_the_operation_queue_hands_out_events_as_they_arrive():
    queue = RealTimeSchedulerQueue()
    for event in (_event(3, "c"), _event(1, "a"), _event(None, "now")):
        await queue.add_schedule_event(event)

    assert await _drain(queue) == ["c", "a", "now"]


@pytest.mark.asyncio
async def test_the_simulation_queue_hands_out_events_by_time_then_as_added():
    queue = MultiNightSchedulerQueue()
    await queue.add_schedule_events(
        [_event(3, "c"), _event(1, "a"), _event(3, "d"), _event(None, "now"), _event(2, "b")]
    )

    assert await _drain(queue) == ["now", "a", "b", "c", "d"]


@pytest.mark.asyncio
@pytest.mark.parametrize("queue_class", [RealTimeSchedulerQueue, MultiNightSchedulerQueue])
async def test_both_queues_ignore_a_missing_event(queue_class):
    queue = queue_class()
    await queue.add_schedule_event(None)

    assert queue.empty()


@pytest.mark.asyncio
@pytest.mark.parametrize("queue_class", [RealTimeSchedulerQueue, MultiNightSchedulerQueue])
async def test_both_queues_hand_the_next_event_to_the_callback(queue_class):
    queue = queue_class()
    await queue.add_schedule_event(_event(1, "a"))

    async def callback(event):
        return f"plan for {event.description}"

    event, result = await queue.consume_events(callback)

    assert event.description == "a"
    assert result == "plan for a"


@pytest.mark.asyncio
@pytest.mark.parametrize("queue_class", [RealTimeSchedulerQueue, MultiNightSchedulerQueue])
async def test_a_failed_callback_still_says_which_event_it_took(queue_class):
    queue = queue_class()
    await queue.add_schedule_event(_event(1, "a"))
    cause = RuntimeError("boom")

    async def callback(event):
        raise cause

    with pytest.raises(EventHandlingError, match="boom") as raised:
        await queue.consume_events(callback)

    assert raised.value.event.description == "a"
    assert raised.value.__cause__ is cause
    assert queue.empty()


@pytest.mark.asyncio
@pytest.mark.parametrize("queue_class", [RealTimeSchedulerQueue, MultiNightSchedulerQueue])
async def test_closing_either_queue_drops_what_is_waiting(queue_class):
    queue = queue_class()
    await queue.add_schedule_event(_event(1, "a"))
    await queue.add_schedule_event(_event(2, "b"))

    await queue.close()

    assert queue.empty()
