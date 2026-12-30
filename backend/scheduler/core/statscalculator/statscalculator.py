# Copyright (c) 2016-2024 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause

from collections import Counter
from datetime import datetime, timedelta
from typing import Dict, FrozenSet, List, Tuple

import numpy as np
from lucupy.minimodel import Band, ProgramID, NightIndex, Program, TooType

from scheduler.core.components.collector import Collector
from scheduler.core.components.ranker import Ranker
from scheduler.core.events.queue import NightlyTimeline
from scheduler.core.plans import NightStats
from scheduler.core.statscalculator.run_summary import RunSummary, Summary
from scheduler.core.types import TimeLossType
from scheduler.graphql_mid.scalars import Sites
from scheduler.services import logger_factory


__all__ = [
    'StatCalculator',
]


logger = logger_factory.create_logger(__name__)


class StatCalculator:
    """
    Interface for stats in the calculation and results of plans.
    """

    _UNSCHEDULE_KEY: TimeLossType = 'unschedule'
    _WEATHER_KEY: TimeLossType = 'weather'
    _FAULT_KEY: TimeLossType = 'faults'

    @staticmethod
    def visible_windows(
        visibility_slot_idx: np.ndarray, night_start: datetime, time_slot_length: timedelta
    ) -> List[Tuple[datetime, datetime]]:
        """Group the visible slots into contiguous ranges of time, end exclusive."""
        if len(visibility_slot_idx) == 0:
            return []
        idx = np.asarray(visibility_slot_idx)
        breaks = np.where(np.diff(idx) > 1)[0]
        starts = np.concatenate(([idx[0]], idx[breaks + 1]))
        ends = np.concatenate((idx[breaks], [idx[-1]])) + 1
        return [
            (night_start + int(s) * time_slot_length, night_start + int(e) * time_slot_length)
            for s, e in zip(starts, ends)
        ]

    @staticmethod
    def calculate_stitched_timeline_stats(
        timeline: NightlyTimeline, nights: FrozenSet[NightIndex], sites: Sites, collector: Collector, ranker: Ranker
    ) -> RunSummary:

        # scores_per_program: Dict[ProgramID, float] = {}
        metrics_per_program: Dict[ProgramID, float] = {}
        metrics_per_band: Dict[str, float] = {}
        programs = {}

        for night_idx in nights:
            for site in sites:
                # A night or a site not planned yet (a run in progress) has nothing to add.
                entries = timeline.stitched_timeline.get(night_idx, {}).get(site, [])
                for entry_idx in range(len(entries)):
                    entry = entries[entry_idx]
                    # Some plans are shown empty if the telescope is closed.
                    if entry.plan_generated is None:
                        continue

                    plan = entry.plan_generated  # Update last plan

                    if entry_idx == len(entries) - 1:
                        for v in plan.visits:
                            # The visit keeps its own Observation: in RT the collector is rebuilt on every
                            # event, so observations from earlier plans might not be in it anymore.
                            obs = v.observation
                            program = collector.get_program(obs.belongs_to)
                            if program is None:
                                logger.warning(
                                    f'Program {obs.belongs_to.id} for observation {obs.id.id} '
                                    f'not found in the collector, skipping it in the run summary.'
                                )
                                continue

                            # Check if program is on the table
                            metrics_per_program.setdefault(program.id, 0.0)
                            metrics_per_band.setdefault(obs.band.name, 0.0)
                    # Workaround for band for calibrations, and because programs can have multiple bands
                    metrics_per_band['BAND1'] = 0.0
                    metrics_per_band['BAND2'] = 0.0
                    metrics_per_band['BAND3'] = 0.0
                    metrics_per_band['BAND4'] = 0.0

                    # Calculate night stats for the plan
                    n_toos = 0
                    plan_score = 0
                    plan_conditions = []
                    completion_fraction: Counter[Band] = Counter({b: 0 for b in Band})

                    # Altitudes are only calculated once per plan: previous entries are revisited on every
                    # RT event, and their target info might not be in the current collector anymore.
                    calculate_alt_degs = len(plan.alt_degs) != len(plan.visits)
                    if calculate_alt_degs:
                        plan.alt_degs = []

                    for visit in plan.visits:
                        obs = visit.observation
                        # check if obs is a too
                        if obs.too_type is not None and obs.too_type != TooType.NONE:
                            n_toos += 1

                        # add to plan_score
                        plan_score += visit.score

                        # add used conditions
                        plan_conditions.append(obs.constraints.conditions)

                        # check completion
                        completion_fraction[obs.band] += 1

                        # Like altitudes, windows are kept from the first time they are calculated.
                        if visit.visible_windows is None:
                            ti = collector.get_target_info(obs.id)
                            if ti is not None and night_idx in ti:
                                visit.visible_windows = StatCalculator.visible_windows(
                                    ti[night_idx].visibility_slot_idx, plan.start, plan.time_slot_length
                                )

                        # Calculate altitude data
                        if not calculate_alt_degs:
                            continue
                        ti = collector.get_target_info(obs.id)
                        if ti is None or night_idx not in ti:
                            logger.warning(f'No target info for observation {obs.id.id} on night {night_idx}.')
                            # Keep alt_degs aligned with the visits, as they are zipped together.
                            plan.alt_degs.append([])
                            continue
                        end_time_slot = visit.start_time_slot + visit.time_slots
                        values = ti[night_idx].alt[visit.start_time_slot : end_time_slot]
                        alt_degs = [val.dms[0] + (val.dms[1] / 60) + (val.dms[2] / 3600) for val in values]
                        plan.alt_degs.append(alt_degs)

                    program_completion = {
                        p.id: StatCalculator.calculate_program_completion(programs[p]) for p in programs
                    }
                    # TODO: this should be populated inside the plan. At runtime even.
                    plan.night_stats = NightStats(plan_score, n_toos, completion_fraction, program_completion)

        plans_summary: Summary = {}
        for p_id in metrics_per_program:
            program = collector.get_program(p_id)
            completion_bands = StatCalculator.calculate_program_completion_band(program)
            completion_str = StatCalculator.calculate_program_completion(program)
            metric_total = 0.0
            for band in completion_bands.keys():
                metric, _ = ranker.metric_slope(
                    np.array([completion_bands[band]]), np.array([band.value]), np.array([0.8]), program.thesis
                )
                metrics_per_band[band.name] += metric[0]
                # For now sum all the metrics
                metric_total += metric[0]
            plans_summary[p_id.id] = (completion_str, metric_total)

        return RunSummary(plans_summary, metrics_per_band)

    @staticmethod
    def calculate_program_completion(program: Program) -> str:

        total_used = program.program_used()
        prog_total = program.program_awarded()
        return f'{float((total_used.total_seconds()) / prog_total.total_seconds()) * 100:.1f}%'

    @staticmethod
    def calculate_program_completion_band(program: Program) -> str:
        """Completion by band"""

        completion = {}
        for band in program.bands():
            total_used = program.program_used(band=band)
            prog_total = program.program_awarded(band=band)
            completion[band] = total_used.total_seconds() / prog_total.total_seconds()

        return completion
