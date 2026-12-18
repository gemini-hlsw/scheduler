# Copyright (c) 2016-2026 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
"""Daily Sight DB cleanup: past nights, completed observations and retired targets.

Nothing reads a night once it has passed: the aggregator computes from today on and
the scheduler plans from tonight on. Yet every observation keeps a row per site per
night of its whole program window, so past nights are most of the Sight DB. This job
deletes ``visibility_data``, ``target_night_data`` and ``night_events`` rows dated
before ``today (UTC) - keep_past_nights``.

Run it as a daily Heroku Scheduler job on the aggregator's app:

    $ cd /home && uv run python -m scheduler.services.visibility_aggregator.retention

It takes the aggregator's coordination row, so it never overlaps an aggregator run
and plan creation waits for it as it does for the aggregator. Deletes run in
committed batches; a run that is stopped resumes from what is left on the next day.

It deletes visibility outside each observation's program window (an ended window, or
nights past an end date that moved earlier), and the visibility of completed observations ``completed_days`` after they
completed. Completed means the execution tracker saw the observation run
(``executed_observations``) and it has since left the READY / ONGOING program dump
(``sight_observations.gone_since``, kept by the aggregator); no ODB call is needed.

A target goes ``target_days`` after every observation using it was completed or its
program window ended, with its ``target_night_data`` and its registry rows.

Settings: ``visibility_aggregator.retention`` in config.yaml. Rules and reasoning:
sight_retention_plan.md at the repo root.
"""

import asyncio
from datetime import date, datetime, timedelta, timezone

from lucupy.observatory.abstract import ObservatoryProperties
from lucupy.observatory.gemini.geminiproperties import GeminiProperties
from sqlalchemy import Integer, String, bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY

from scheduler.config import config
from scheduler.services import logger_factory
from scheduler.services.sight.database.connection import (
    dispose_engine,
    init_db_engine,
    session_scope,
)
from scheduler.services.visibility_aggregator import coordination
from scheduler.services.visibility_aggregator.aggregator import is_night_in_progress
from scheduler.services.visibility_aggregator.runner import (
    _heartbeat_loop,
    _holder,
    _install_signal_handlers,
)

_logger = logger_factory.create_logger(__name__, with_id=False)

_retention_config = config.visibility_aggregator.retention

# Child tables first: visibility_data and target_night_data reference targets and
# sites, not night_events, so this order never trips a foreign key. Each table has
# an index that starts with night_date, which the batch SELECT uses.
_PAST_NIGHT_TABLES = ("visibility_data", "target_night_data", "night_events")


def past_night_cutoff(today: date, keep_past_nights: int) -> date:
    """Rows with night_date before this are deleted."""
    return today - timedelta(days=max(0, keep_past_nights))


async def _count_before(table: str, cutoff: date) -> int:
    async with session_scope() as session:
        result = await session.execute(
            text(f"SELECT count(*) FROM {table} WHERE night_date < :cutoff"), {"cutoff": cutoff}
        )
        return int(result.scalar_one())


async def _delete_in_batches(label: str, stmt, params: dict, batch_size: int) -> int:
    """Run a ``DELETE ... WHERE id IN (SELECT ... LIMIT :batch)`` until it deletes less than a batch.

    Each batch is its own committed transaction.
    """
    deleted = 0
    while True:
        async with session_scope() as session:
            result = await session.execute(stmt, {**params, "batch": batch_size})
            batch_deleted = result.rowcount or 0
        deleted += batch_deleted
        if batch_deleted:
            _logger.info(f"{label}: {deleted} rows deleted so far.")
        if batch_deleted < batch_size:
            return deleted
        # Let the heartbeat task and a shutdown signal in between batches.
        await asyncio.sleep(0)


async def _delete_before(table: str, cutoff: date, batch_size: int) -> int:
    """Delete rows of ``table`` dated before ``cutoff``, one committed batch at a time."""
    # Postgres DELETE has no LIMIT, so each batch picks its ids in a subquery.
    stmt = text(f"DELETE FROM {table} WHERE id IN (SELECT id FROM {table} WHERE night_date < :cutoff LIMIT :batch)")
    return await _delete_in_batches(table, stmt, {"cutoff": cutoff}, batch_size)


# Rule 2. Visibility outside the observation's program window (sight_observations.window_end):
# every row of an observation whose window ended before the cutoff, and the rows past the end
# of a window that moved earlier. Rule 0 already took the past nights; this takes what is left.
_OUT_OF_WINDOW_VISIBILITY = """
    SELECT v.id
    FROM visibility_data AS v
    JOIN sight_observations AS s ON s.observation_id = v.observation_id
    WHERE s.window_end < :cutoff OR v.night_date > s.window_end
"""


async def _count_out_of_window_visibility(cutoff: date) -> int:
    async with session_scope() as session:
        result = await session.execute(
            text(f"SELECT count(*) FROM ({_OUT_OF_WINDOW_VISIBILITY}) AS rows"), {"cutoff": cutoff}
        )
        return int(result.scalar_one())


async def _delete_out_of_window_visibility(cutoff: date, batch_size: int) -> int:
    stmt = text(f"DELETE FROM visibility_data WHERE id IN ({_OUT_OF_WINDOW_VISIBILITY} LIMIT :batch)")
    return await _delete_in_batches("visibility_data (outside window)", stmt, {"cutoff": cutoff}, batch_size)


# Rule 1. Completed = executed (executed_observations) and gone from the READY / ONGOING
# program dump (sight_observations.gone_since). Retired at the later of the two, so an
# observation that ran and was then pulled out (INACTIVE) also gets the full grace period.
_RETIRE_COMPLETED = """
    UPDATE sight_observations AS s
    SET retired_at = GREATEST(e.last_executed_at, s.gone_since)
    FROM executed_observations AS e
    WHERE e.observation_id = s.observation_id
      AND s.gone_since IS NOT NULL
      AND s.retired_at IS NULL
"""

_COUNT_TO_RETIRE = """
    SELECT count(*)
    FROM sight_observations AS s
    JOIN executed_observations AS e ON e.observation_id = s.observation_id
    WHERE s.gone_since IS NOT NULL AND s.retired_at IS NULL
"""

_COMPLETED_VISIBILITY = """
    SELECT v.id
    FROM visibility_data AS v
    JOIN sight_observations AS s ON s.observation_id = v.observation_id
    WHERE s.retired_at < :retired_before
"""


async def _retire_completed(dry_run: bool) -> int:
    """Mark completed observations (retired_at). With dry_run, count those that would be."""
    async with session_scope() as session:
        if dry_run:
            return int((await session.execute(text(_COUNT_TO_RETIRE))).scalar_one())
        result = await session.execute(text(_RETIRE_COMPLETED))
        return result.rowcount or 0


async def _count_completed_visibility(retired_before: datetime) -> int:
    async with session_scope() as session:
        result = await session.execute(
            text(f"SELECT count(*) FROM ({_COMPLETED_VISIBILITY}) AS rows"), {"retired_before": retired_before}
        )
        return int(result.scalar_one())


async def _delete_completed_visibility(retired_before: datetime, batch_size: int) -> int:
    """Delete visibility_data of observations completed before ``retired_before``."""
    stmt = text(f"DELETE FROM visibility_data WHERE id IN ({_COMPLETED_VISIBILITY} LIMIT :batch)")
    return await _delete_in_batches("visibility_data (completed)", stmt, {"retired_before": retired_before}, batch_size)


# Rule 3. A target is retired when every observation using it (by name, as Stage 1 keys
# targets) is completed (retired_at) or expired (program window ended), and the last of
# them did so before :retired_before. Targets with no registry row at all are left alone:
# right after the deploy, before the aggregator first fills the registry, that is all of them.
_RETIRED_TARGETS = """
    SELECT t.id, t.name
    FROM targets AS t
    JOIN (
        SELECT target_name,
               bool_and(retired_at IS NOT NULL OR COALESCE(window_end < :today, false)) AS all_done,
               max(COALESCE(retired_at, window_end::timestamp AT TIME ZONE 'UTC')) AS done_at
        FROM sight_observations
        WHERE target_name IS NOT NULL
        GROUP BY target_name
    ) AS s ON s.target_name = t.name
    WHERE s.all_done AND s.done_at < :retired_before
    ORDER BY t.id
"""

# Targets deleted per pass: their rows go in batches, then the targets rows themselves.
_TARGET_CHUNK = 500


async def _retired_targets(today: date, retired_before: datetime) -> list[tuple[int, str]]:
    async with session_scope() as session:
        result = await session.execute(text(_RETIRED_TARGETS), {"today": today, "retired_before": retired_before})
        return [(row.id, row.name) for row in result]


async def _count_target_night_data(target_ids: list[int]) -> int:
    async with session_scope() as session:
        result = await session.execute(
            text("SELECT count(*) FROM target_night_data WHERE target_id = ANY(:ids)").bindparams(
                bindparam("ids", type_=ARRAY(Integer))
            ),
            {"ids": target_ids},
        )
        return int(result.scalar_one())


async def _delete_targets(targets: list[tuple[int, str]], batch_size: int) -> dict:
    """Delete retired targets with everything that references them, and their registry rows.

    Foreign-key order: visibility_data and target_night_data, then targets. Registry rows go
    too; an observation that comes back to READY is registered again by the aggregator.
    """
    counts = {"visibility_data_targets": 0, "target_night_data_targets": 0, "targets": 0, "registry": 0}
    ids_param = bindparam("ids", type_=ARRAY(Integer))
    names_param = bindparam("names", type_=ARRAY(String))
    for offset in range(0, len(targets), _TARGET_CHUNK):
        chunk = targets[offset : offset + _TARGET_CHUNK]
        ids = [target_id for target_id, _ in chunk]
        names = sorted({name for _, name in chunk})
        for table, key in (
            ("visibility_data", "visibility_data_targets"),
            ("target_night_data", "target_night_data_targets"),
        ):
            stmt = text(
                f"DELETE FROM {table} WHERE id IN (SELECT id FROM {table} WHERE target_id = ANY(:ids) LIMIT :batch)"
            ).bindparams(ids_param)
            counts[key] += await _delete_in_batches(f"{table} (retired targets)", stmt, {"ids": ids}, batch_size)
        async with session_scope() as session:
            result = await session.execute(
                text("DELETE FROM targets WHERE id = ANY(:ids)").bindparams(ids_param), {"ids": ids}
            )
            counts["targets"] += result.rowcount or 0
            await session.execute(
                text(
                    "DELETE FROM executed_observations WHERE observation_id IN "
                    "(SELECT observation_id FROM sight_observations WHERE target_name = ANY(:names))"
                ).bindparams(names_param),
                {"names": names},
            )
            result = await session.execute(
                text("DELETE FROM sight_observations WHERE target_name = ANY(:names)").bindparams(names_param),
                {"names": names},
            )
            counts["registry"] += result.rowcount or 0
        _logger.info(f"Retired targets: {counts['targets']}/{len(targets)} deleted so far.")
        await asyncio.sleep(0)
    return counts


async def _heartbeat(counts: dict) -> None:
    async with session_scope() as session:
        await coordination.heartbeat_aggregator(session, {"phase": "retention", **counts})


async def run_retention(now: datetime) -> dict:
    """Delete (or with dry_run, count) what the retention rules drop. Returns counts per step."""
    today = now.date()
    cutoff = past_night_cutoff(today, int(_retention_config.keep_past_nights))
    dry_run = bool(_retention_config.dry_run)
    batch_size = max(1, int(_retention_config.delete_batch_size))
    _logger.info(f"{'Dry run: counting' if dry_run else 'Deleting'} rows of nights before {cutoff}.")

    counts: dict = {"cutoff": cutoff.isoformat(), "dry_run": dry_run}
    for table in _PAST_NIGHT_TABLES:
        if dry_run:
            counts[table] = await _count_before(table, cutoff)
        else:
            counts[table] = await _delete_before(table, cutoff, batch_size)
        _logger.info(f"{table}: {counts[table]} rows {'would be deleted' if dry_run else 'deleted'}.")
        await _heartbeat(counts)

    # Rule 2: visibility outside the observation's program window.
    if dry_run:
        counts["visibility_data_out_of_window"] = await _count_out_of_window_visibility(cutoff)
    else:
        counts["visibility_data_out_of_window"] = await _delete_out_of_window_visibility(cutoff, batch_size)
    _logger.info(
        f"visibility_data outside its program window: {counts['visibility_data_out_of_window']} rows "
        f"{'would be deleted' if dry_run else 'deleted'}."
    )
    await _heartbeat(counts)

    # Rule 1: visibility of observations completed more than completed_days ago. Past nights
    # are already gone (rule 0), so these are the future nights they no longer need.
    retired_before = now - timedelta(days=float(_retention_config.completed_days))
    counts["observations_retired"] = await _retire_completed(dry_run)
    _logger.info(
        f"{counts['observations_retired']} observations {'would be newly' if dry_run else 'newly'} marked completed."
    )
    if dry_run:
        # Counts only observations already marked; those the step above would mark are not.
        counts["visibility_data_completed"] = await _count_completed_visibility(retired_before)
    else:
        counts["visibility_data_completed"] = await _delete_completed_visibility(retired_before, batch_size)
    _logger.info(
        f"visibility_data of observations completed before {retired_before.isoformat()}: "
        f"{counts['visibility_data_completed']} rows {'would be deleted' if dry_run else 'deleted'}."
    )
    await _heartbeat(counts)

    # Rule 3: targets whose observations are all completed or expired, the last more than
    # target_days ago. Runs after rule 1 so observations it just marked count.
    targets_retired_before = now - timedelta(days=float(_retention_config.target_days))
    targets = await _retired_targets(today, targets_retired_before)
    if dry_run:
        counts["targets"] = len(targets)
        counts["target_night_data_targets"] = await _count_target_night_data([t for t, _ in targets])
        _logger.info(
            f"{counts['targets']} retired targets would be deleted, "
            f"with {counts['target_night_data_targets']} target_night_data rows."
        )
    else:
        counts.update(await _delete_targets(targets, batch_size))
        _logger.info(
            f"Retired targets (last observation done before {targets_retired_before.isoformat()}): "
            f"{counts['targets']} deleted, with {counts['target_night_data_targets']} target_night_data and "
            f"{counts['visibility_data_targets']} visibility_data rows."
        )
    await _heartbeat(counts)
    return counts


async def _run() -> int:
    if not bool(_retention_config.enabled):
        _logger.info("Retention is disabled (visibility_aggregator.retention.enabled); nothing to do.")
        return 0
    ObservatoryProperties.set_properties(GeminiProperties)
    _install_signal_handlers()
    await init_db_engine()
    try:
        # Never delete while a night is being executed.
        if is_night_in_progress():
            _logger.info("A night is in progress; skipping retention.")
            return 0

        async with session_scope() as ctrl:
            if await coordination.is_plan_in_progress(ctrl):
                _logger.info("Operation process is computing a plan; skipping retention.")
                return 0
            acquired = await coordination.acquire_aggregator(ctrl, f"retention:{_holder()}")
        if not acquired:
            _logger.info("The aggregator (or another retention run) holds the lock; skipping retention.")
            return 0

        stop_heartbeat = asyncio.Event()
        heartbeat_task = asyncio.create_task(_heartbeat_loop(stop_heartbeat))
        try:
            result = await run_retention(datetime.now(timezone.utc))
            _logger.info(f"Retention complete: {result}")
        finally:
            stop_heartbeat.set()
            heartbeat_task.cancel()
            try:
                await heartbeat_task
            except asyncio.CancelledError:
                pass
            try:
                async with session_scope() as release:
                    await coordination.release_aggregator(release)
            except Exception as exc:
                _logger.warning(
                    f"Could not release the coordination row cleanly ({exc}); it will expire after stale_after_seconds."
                )
        return 0
    except asyncio.CancelledError:
        _logger.warning("Retention run cancelled by shutdown signal; batches deleted so far are committed.")
        return 0
    except Exception as exc:
        # Committed batches persist; the next daily run deletes what is left.
        _logger.error(f"Retention run failed: {exc}", exc_info=True)
        return 1
    finally:
        await dispose_engine()


def main() -> None:
    raise SystemExit(asyncio.run(_run()))


if __name__ == "__main__":
    main()
