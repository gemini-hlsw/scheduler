# Copyright (c) 2016-2026 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
"""
Show how much of the Postgres database each part of the scheduler uses.

Groups tables into Sight visibility data, plan storage (generated_plans) and other,
and prints each group's and each table's size as an amount and a percentage of the
whole database. Read-only: it only queries Postgres catalog views.

Usage:
    DATABASE_URL=postgres://... python backend/scheduler/scripts/db_size_report.py

On Heroku:
    heroku run -a scheduler-realtime python scheduler/scripts/db_size_report.py
"""

import asyncio
import os
import sys
from urllib.parse import urlsplit

import asyncpg

PLAN_TABLES = {"generated_plans"}
SIGHT_TABLES = {
    "sites",
    "night_events",
    "targets",
    "target_night_data",
    "visibility_data",
    "scheduler_coordination",
}

# Total includes indexes and TOAST (where large JSONB plans are stored out of line).
TABLE_SIZES_SQL = """
SELECT
    c.relname                                   AS name,
    pg_total_relation_size(c.oid)               AS total,
    pg_relation_size(c.oid)                     AS data,
    pg_indexes_size(c.oid)                      AS indexes,
    pg_total_relation_size(c.oid)
        - pg_relation_size(c.oid)
        - pg_indexes_size(c.oid)                AS toast,
    COALESCE(s.n_live_tup, 0)                   AS live_rows,
    COALESCE(s.n_dead_tup, 0)                   AS dead_rows
FROM pg_class c
JOIN pg_namespace n ON n.oid = c.relnamespace
LEFT JOIN pg_stat_user_tables s ON s.relid = c.oid
WHERE c.relkind IN ('r', 'p', 'm')
  AND n.nspname NOT IN ('pg_catalog', 'information_schema')
  AND n.nspname NOT LIKE 'pg_toast%'
ORDER BY total DESC
"""


def database_url() -> str:
    url = os.environ.get("DATABASE_URL")
    if not url:
        sys.exit("DATABASE_URL is not set.")
    # asyncpg only accepts plain postgres:// or postgresql:// URLs, not SQLAlchemy's
    # postgresql+asyncpg:// form used elsewhere in the repo.
    return url.replace("postgresql+asyncpg://", "postgresql://", 1)


def human(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{n} B"


def pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:5.1f}%" if whole else "  n/a"


def group_of(table: str) -> str:
    if table in PLAN_TABLES:
        return "Plan storage"
    if table in SIGHT_TABLES:
        return "Sight visibility"
    return "Other"


async def main() -> None:
    url = database_url()
    # Heroku Postgres (*.amazonaws.com) rejects non-SSL logins; same rule as
    # sight/database/connection.py. Local containers skip SSL.
    # Match on the parsed hostname, not the raw URL, so a password or path that
    # happens to contain "amazonaws.com" can't change the SSL decision.
    host = urlsplit(url).hostname or ""
    ssl = "require" if host == "amazonaws.com" or host.endswith(".amazonaws.com") else None
    conn = await asyncpg.connect(url, ssl=ssl)
    try:
        db_total = await conn.fetchval("SELECT pg_database_size(current_database())")
        rows = await conn.fetch(TABLE_SIZES_SQL)
    finally:
        await conn.close()

    groups: dict[str, int] = {}
    for r in rows:
        g = group_of(r["name"])
        groups[g] = groups.get(g, 0) + r["total"]
    # Space not owned by any user table: system catalogs, free pages, etc.
    groups["Postgres overhead"] = max(db_total - sum(groups.values()), 0)

    print(f"Database total: {human(db_total)}\n")
    print(f"{'Group':<20} {'Share':>7} {'Size':>10}")
    for g, size in sorted(groups.items(), key=lambda kv: -kv[1]):
        print(f"{g:<20} {pct(size, db_total):>7} {human(size):>10}")

    print(
        f"\n{'Table':<24} {'Group':<17} {'Share':>7} {'Total':>10} "
        f"{'Data':>10} {'Indexes':>10} {'TOAST':>10} {'Live rows':>12} {'Dead %':>7}"
    )
    for r in rows:
        dead_share = pct(r["dead_rows"], r["live_rows"] + r["dead_rows"])
        print(
            f"{r['name']:<24} {group_of(r['name']):<17} {pct(r['total'], db_total):>7} "
            f"{human(r['total']):>10} {human(r['data']):>10} {human(r['indexes']):>10} "
            f"{human(r['toast']):>10} {r['live_rows']:>12,} {dead_share:>7}"
        )


if __name__ == "__main__":
    asyncio.run(main())
