from datetime import datetime, date
from typing import Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from enum import Enum


class TargetTag(str, Enum):
    """Type of non-sidereal target."""

    MAJORBODY = "majorbody"
    ASTEROID = "asteroid"
    COMET = "comet"
    OTHER = "other"


class Base(DeclarativeBase):
    """Base class for all models."""

    pass


class Site(Base):
    """
    Observatory site.
    """

    __tablename__ = "sites"

    id: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    name: Mapped[str] = mapped_column(String(100), nullable=False, unique=True)
    latitude: Mapped[float] = mapped_column(Float, nullable=False, comment="Degrees")
    longitude: Mapped[float] = mapped_column(Float, nullable=False, comment="Degrees")
    elevation: Mapped[float] = mapped_column(Float, nullable=False, comment="Meters")

    # Relationships
    night_events: Mapped[list["NightEvent"]] = relationship(back_populates="site")
    target_night_data: Mapped[list["TargetNightData"]] = relationship(back_populates="site")

    def __repr__(self) -> str:
        return f"<Site {self.name}>"


class NightEvent(Base):
    """
    Night events and ephemeris data for a single night at a single site.

    Timestamps are stored as UTC datetime.
    Arrays (sun_alt, moon_alt, etc.) have shape (night_duration_minutes,).
    """

    __tablename__ = "night_events"
    __table_args__ = (
        UniqueConstraint("site_id", "night_date", name="uq_night_events_site_night"),
        Index("ix_night_events_night_date", "night_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    site_id: Mapped[int] = mapped_column(SmallInteger, ForeignKey("sites.id"), nullable=False)
    night_date: Mapped[date] = mapped_column(Date, nullable=False)

    # Night boundaries
    night_duration_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    sunset: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    sunrise: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    night_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    night_end: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    midnight: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    # Twilights
    twilight_evening_12: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    twilight_morning_12: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    # Moon events
    moonrise: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    moonset: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    # Sun arrays (shape: night_duration_minutes) - stored in radians
    sun_alt: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    sun_az: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    sun_par_ang: Mapped[Optional[bytes]] = mapped_column(LargeBinary, nullable=True)

    # Moon arrays (shape: night_duration_minutes) - stored in radians
    moon_alt: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    moon_az: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    moon_par_ang: Mapped[Optional[bytes]] = mapped_column(LargeBinary, nullable=True)
    moon_ra: Mapped[bytes] = mapped_column(LargeBinary, nullable=False, comment="Degrees")
    moon_dec: Mapped[bytes] = mapped_column(LargeBinary, nullable=False, comment="Degrees")
    moon_dist: Mapped[bytes] = mapped_column(
        LargeBinary, nullable=False, comment="Meters, shape (night_duration_minutes,)"
    )

    # Sun-moon angular separation
    sun_moon_ang: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)

    # Local sidereal time array (radians)
    local_sidereal_times: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)

    # Metadata
    computed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())

    # Relationships
    site: Mapped["Site"] = relationship(back_populates="night_events")

    def __repr__(self) -> str:
        return f"<NightEvent site={self.site_id} night={self.night_date}>"


class Target(Base):
    """
    Astronomical target.

    For sidereal targets, base_ra and base_dec are the fixed coordinates.
    For non-sidereal targets, coordinates are computed via Horizons and stored
    in TargetNightData as arrays.
    """

    __tablename__ = "targets"
    __table_args__ = (Index("ix_targets_is_sidereal", "is_sidereal"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    is_sidereal: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)

    base_ra: Mapped[Optional[float]] = mapped_column(Float, nullable=True, comment="Degrees")
    base_dec: Mapped[Optional[float]] = mapped_column(Float, nullable=True, comment="Degrees")
    pm_ra: Mapped[float | None] = mapped_column(Float, nullable=True, comment="Proper motion RA, mas/yr")
    pm_dec: Mapped[float | None] = mapped_column(Float, nullable=True, comment="Proper motion Dec, mas/yr")

    # Epoch for coordinates
    epoch: Mapped[float | None] = mapped_column(
        Float, nullable=True, default=2000.0, comment="Coordinate epoch, e.g. 2000.0"
    )

    # Nonsidereal targets
    horizons_id: Mapped[Optional[str]] = mapped_column(
        String(100), nullable=True, comment="NAIF ID or name for Horizons lookup"
    )
    tag: Mapped[Optional[str]] = mapped_column(
        String(50), nullable=True, comment="Target type: majorbody, asteroid, comet, other"
    )

    # Timestamps for cache invalidation
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    # Relationships
    night_data: Mapped[list["TargetNightData"]] = relationship(back_populates="target")

    def __repr__(self) -> str:
        return f"<Target {self.name} sidereal={self.is_sidereal}>"


class TargetNightData(Base):
    """
    Stage 1 calculation results: target position data for a single night at a single site.

    All angular arrays are stored in radians with shape (night_duration_minutes,).
    RA/Dec arrays are in degrees.

    For sidereal targets, ra/dec arrays are constant (but stored as arrays for uniform handling).
    For non-sidereal targets, ra/dec vary per minute (from Horizons).
    """

    __tablename__ = "target_night_data"
    __table_args__ = (
        UniqueConstraint("target_id", "site_id", "night_date", name="uq_target_night_data_target_site_night"),
        Index("ix_target_night_data_night_date", "night_date"),
        Index("ix_target_night_data_target_id", "target_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    target_id: Mapped[int] = mapped_column(Integer, ForeignKey("targets.id"), nullable=False)
    site_id: Mapped[int] = mapped_column(SmallInteger, ForeignKey("sites.id"), nullable=False)
    night_date: Mapped[date] = mapped_column(Date, nullable=False)

    # Denormalized for convenience (must match night_events.night_duration_minutes)
    night_duration_minutes: Mapped[int] = mapped_column(Integer, nullable=False)

    # Coordinate arrays (degrees) - shape: (night_duration_minutes,)
    ra: Mapped[bytes] = mapped_column(LargeBinary, nullable=False, comment="Degrees")
    dec: Mapped[bytes] = mapped_column(LargeBinary, nullable=False, comment="Degrees")

    # Position arrays (radians) - shape: (night_duration_minutes,)
    alt: Mapped[bytes] = mapped_column(LargeBinary, nullable=False, comment="Radians")
    az: Mapped[bytes] = mapped_column(LargeBinary, nullable=False, comment="Radians")
    hourangle: Mapped[bytes] = mapped_column(LargeBinary, nullable=False, comment="Radians")
    airmass: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    par_ang: Mapped[Optional[bytes]] = mapped_column(LargeBinary, nullable=True, comment="Radians")

    # Cache invalidation: snapshot of target.updated_at when computed
    target_updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    computed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    # Relationships
    target: Mapped["Target"] = relationship(back_populates="night_data")
    site: Mapped["Site"] = relationship(back_populates="target_night_data")

    def is_stale(self, target: Target) -> bool:
        """Check if this cached data is outdated."""
        return self.target_updated_at < target.updated_at

    def __repr__(self) -> str:
        return f"<TargetNightData target={self.target_id} site={self.site_id} night={self.night_date}>"


class VisibilityData(Base):
    """
    Pre-calculated Stage 2 visibility data.
    """

    __tablename__ = "visibility_data"
    __table_args__ = (
        UniqueConstraint(
            "observation_id", "target_id", "site_id", "night_date", name="uq_visibility_observation_night"
        ),
        Index("ix_visibility_target_date", "target_id", "night_date"),
        Index("ix_visibility_observation", "observation_id"),
        # Serves the night+site reads: the "visible tonight" list and the
        # per-night coverage check. The two indexes above lead with target_id
        # and observation_id, so neither helps that access path.
        Index("ix_visibility_night_site", "night_date", "site_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    # Observation reference
    observation_id: Mapped[str] = mapped_column(String(255), nullable=False)

    # Target and site
    target_id: Mapped[int] = mapped_column(Integer, ForeignKey("targets.id"), nullable=False)
    site_id: Mapped[int] = mapped_column(SmallInteger, ForeignKey("sites.id"), nullable=False)
    night_date: Mapped[date] = mapped_column(Date, nullable=False)

    # Results
    remaining_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    visible_ranges: Mapped[list] = mapped_column(JSONB, nullable=False)  # [[start, end], ...]

    # Metadata
    computed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    # Relationships
    target: Mapped["Target"] = relationship()
    site: Mapped["Site"] = relationship()

    def __repr__(self) -> str:
        return f"<VisibilityData obs={self.observation_id} night={self.night_date}>"


class SchedulerCoordination(Base):
    """
    Cross-process coordination state, shared via Postgres between the always-on
    operation dyno and the one-off visibility-aggregator cron dyno.

    One row per coordinated activity, keyed by ``name``:
      - ``visibility_aggregator`` — set active while the aggregator runs so the
        operation process blocks plan creation until it finishes.
      - ``night_execution`` — set active while the operation process is computing
        a plan, so the aggregator does not start work concurrently.

    ``heartbeat_at`` plus a staleness threshold lets a consumer treat a crashed
    holder's row as inactive instead of wedging the interlock forever.
    """

    __tablename__ = "scheduler_coordination"

    name: Mapped[str] = mapped_column(String(64), primary_key=True)
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    holder: Mapped[Optional[str]] = mapped_column(
        String(255), nullable=True, comment="Dyno / process that owns the row"
    )
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    heartbeat_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    detail: Mapped[Optional[dict]] = mapped_column(JSONB, nullable=True)

    def __repr__(self) -> str:
        return f"<SchedulerCoordination {self.name} active={self.active}>"


class GeneratedPlan(Base):
    """
    A plan the real-time engine generated, with the event that triggered it.

    The plan itself is kept as JSONB, in the shape the UI receives it, because its format
    still changes often: a new field needs no migration. Written by
    :mod:`scheduler.services.plan_archive`.

    ``status`` is ``in_effect`` for a plan that took effect at once (the night's first),
    and ``proposed`` for one waiting for a decision. A decision sets ``accepted`` or
    ``discarded`` and who made it; a newer proposal sets ``superseded`` on the one it
    replaces, and ``expired`` is set on one dropped without a decision, at the end of the
    night or when the next plan fails. A row left ``proposed`` is either still waiting or
    was lost when the server restarted.
    """

    __tablename__ = "generated_plans"
    __table_args__ = (
        Index("ix_generated_plans_created_at", "created_at"),
        Index("ix_generated_plans_mode_created_at", "mode", "created_at"),
        Index("ix_generated_plans_night_date_created_at", "night_date", "created_at"),
        Index("ix_generated_plans_proposal_id", "proposal_id", unique=True),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), comment="When the plan was stored"
    )
    app_version: Mapped[str] = mapped_column(
        String(100), nullable=False, comment="APP_VERSION of the server that made it, e.g. 1.4.0-staging-realtime"
    )
    mode: Mapped[str] = mapped_column(
        String(20), nullable=False, comment="SchedulerModes the server runs in: operation, simulation"
    )
    event_type: Mapped[str] = mapped_column(
        String(100), nullable=False, comment="Event class, e.g. OnDemandScheduleEvent"
    )
    event_description: Mapped[str] = mapped_column(Text, nullable=False)
    event_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    event_site: Mapped[Optional[str]] = mapped_column(String(10), nullable=True, comment="Null for both sites")
    night_date: Mapped[Optional[date]] = mapped_column(
        Date, nullable=True, comment="UTC date of the night's morning twilight"
    )
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, comment="in_effect, proposed, accepted, discarded, superseded, expired"
    )
    proposal_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    decided_by: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    decided_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    plan: Mapped[dict] = mapped_column(JSONB, nullable=False, comment="{nightPlans, plansSummary} as sent to the UI")

    def __repr__(self) -> str:
        return f"<GeneratedPlan {self.id} {self.status} event={self.event_type}>"


class ExecutedObservation(Base):
    """
    An observation the ODB reported executing (a SLEW or SEQUENCE event), written by the
    operation dyno's execution tracker.

    Together with ``SightObservation.gone_since`` this tells the retention job an observation
    was completed without asking the ODB: it ran, and it is no longer READY / ONGOING.
    """

    __tablename__ = "executed_observations"

    observation_id: Mapped[str] = mapped_column(String(255), primary_key=True, comment="Reference label")
    site_id: Mapped[int] = mapped_column(SmallInteger, ForeignKey("sites.id"), nullable=False)
    first_executed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    last_executed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    def __repr__(self) -> str:
        return f"<ExecutedObservation {self.observation_id} last={self.last_executed_at}>"


class SightObservation(Base):
    """
    Every observation the aggregator has computed visibility for, and whether it is still in
    the program dump (READY / ONGOING). Kept by the aggregator on each run, read by the
    retention job.

    ``gone_since`` is set on the first run the observation is missing from the dump and cleared
    if it comes back. ``retired_at`` is when the retention job counted it as completed.
    ``target_name`` and ``window_end`` are kept from the last run that saw it, so the retention
    job can still tell when a target's observations are all completed or expired.
    """

    __tablename__ = "sight_observations"
    __table_args__ = (
        Index("ix_sight_observations_retired_at", "retired_at"),
        Index("ix_sight_observations_target_name", "target_name"),
    )

    observation_id: Mapped[str] = mapped_column(String(255), primary_key=True, comment="Reference label")
    # By name, as Stage 1 keys targets: a new target has no id yet when the registry is updated.
    target_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True, comment="targets.name")
    window_end: Mapped[Optional[date]] = mapped_column(Date, nullable=True, comment="Last night of its program")
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    gone_since: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    retired_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    def __repr__(self) -> str:
        return f"<SightObservation {self.observation_id} gone_since={self.gone_since}>"
