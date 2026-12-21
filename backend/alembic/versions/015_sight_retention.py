"""Add executed_observations and sight_observations

Lets the retention job tell that an observation was completed without asking the ODB:
the execution tracker records that it ran (executed_observations), and the aggregator
records when it left the READY / ONGOING program dump (sight_observations.gone_since).
sight_observations also keeps each observation's target and program end, so a target
can be dropped once all its observations are completed or expired.

Revision ID: 015
Revises: 014
Create Date: 2026-12-18

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# Required variables
revision: str = "015"
down_revision: Union[str, None] = "014"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "executed_observations",
        sa.Column("observation_id", sa.String(255), primary_key=True, comment="Reference label"),
        sa.Column("site_id", sa.SmallInteger(), sa.ForeignKey("sites.id"), nullable=False),
        sa.Column("first_executed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_executed_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "sight_observations",
        sa.Column("observation_id", sa.String(255), primary_key=True, comment="Reference label"),
        sa.Column("target_name", sa.String(255), nullable=True, comment="targets.name"),
        sa.Column("window_end", sa.Date(), nullable=True, comment="Last night of its program"),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("gone_since", sa.DateTime(timezone=True), nullable=True),
        sa.Column("retired_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_sight_observations_retired_at", "sight_observations", ["retired_at"])
    op.create_index("ix_sight_observations_target_name", "sight_observations", ["target_name"])


def downgrade() -> None:
    op.drop_index("ix_sight_observations_target_name", table_name="sight_observations")
    op.drop_index("ix_sight_observations_retired_at", table_name="sight_observations")
    op.drop_table("sight_observations")
    op.drop_table("executed_observations")
