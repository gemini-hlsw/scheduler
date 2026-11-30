# Copyright (c) 2016-2026 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause

"""Targets Sight does not know are registered before it is queried, so their observations are not
left out as not visible (e.g. the OCS programs of a validation run)."""

from datetime import date
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from lucupy.minimodel import Site

from scheduler.core.components.collector.collector import Collector
from scheduler.services.sight.calculator.models import BulkTargetCreateResponse, TargetCreate

START, END = date(2018, 10, 23), date(2018, 10, 25)


def _observation(name: str):
    return SimpleNamespace(base_target=lambda: name)


def _collector(monkeypatch) -> Collector:
    obj = Collector.__new__(Collector)
    obj.sites = frozenset({Site.GN, Site.GS})
    # Stand-in for the lucupy -> Sight adapter: the base target here is already its name.
    monkeypatch.setattr(
        "scheduler.core.components.collector.collector.target_create",
        lambda name: TargetCreate(name=name, base_ra=10.0, base_dec=-20.0),
    )
    return obj


def _calc(known: set[str], registered_meanwhile: frozenset[str] = frozenset()):
    """A Calculator mock. Targets in registered_meanwhile are committed by another run while this one waits for
    the registration lock, so only lookups made after taking the lock find them."""
    calc = MagicMock()
    locked = []

    async def get_by_names(names):
        visible = known | (registered_meanwhile if locked else set())
        return {n: object() for n in names if n in visible}

    calc.target_repo.get_by_names = AsyncMock(side_effect=get_by_names)
    calc.target_repo.lock_registration = AsyncMock(side_effect=lambda: locked.append(True))
    calc.create_targets_bulk = AsyncMock(
        side_effect=lambda targets, *_: BulkTargetCreateResponse(created=len(targets), failed=0, targets=[])
    )
    calc.session.commit = AsyncMock()
    return calc


@pytest.mark.asyncio
async def test_registers_only_the_unknown_targets_once_each(monkeypatch):
    obj = _collector(monkeypatch)
    calc = _calc(known={"known"})
    observations = [_observation("known"), _observation("new-a"), _observation("new-a"), _observation("new-b")]

    await obj._register_sight_targets(calc, observations, START, END)

    targets, start, end, site_ids = calc.create_targets_bulk.await_args.args
    assert sorted(t.name for t in targets) == ["new-a", "new-b"]
    assert (start, end, site_ids) == (START, END, ["GN", "GS"])
    calc.target_repo.lock_registration.assert_awaited_once()
    calc.session.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_targets_registered_by_a_concurrent_run_are_not_created_again(monkeypatch):
    """Both runs found new-a missing; the other one registered it while this one waited for the lock."""
    obj = _collector(monkeypatch)
    calc = _calc(known=set(), registered_meanwhile=frozenset({"new-a"}))

    await obj._register_sight_targets(calc, [_observation("new-a"), _observation("new-b")], START, END)

    targets = calc.create_targets_bulk.await_args.args[0]
    assert [t.name for t in targets] == ["new-b"]


@pytest.mark.asyncio
async def test_lock_is_released_when_a_concurrent_run_registered_every_target(monkeypatch):
    obj = _collector(monkeypatch)
    calc = _calc(known=set(), registered_meanwhile=frozenset({"new-a"}))

    await obj._register_sight_targets(calc, [_observation("new-a")], START, END)

    calc.create_targets_bulk.assert_not_awaited()
    # The commit ends the transaction, which releases the lock.
    calc.session.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_nothing_is_written_when_sight_knows_every_target(monkeypatch):
    obj = _collector(monkeypatch)
    calc = _calc(known={"a", "b"})

    await obj._register_sight_targets(calc, [_observation("a"), _observation("b")], START, END)

    calc.target_repo.lock_registration.assert_not_awaited()
    calc.create_targets_bulk.assert_not_awaited()
    calc.session.commit.assert_not_awaited()
