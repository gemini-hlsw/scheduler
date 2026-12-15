# Copyright (c) 2016-2024 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause

from datetime import datetime
from typing import FrozenSet, List, Mapping, Optional

from scheduler.core.calculations.selection import Selection
from scheduler.core.components.optimizer.base import BaseOptimizer
from scheduler.core.plans import Plans

from lucupy.minimodel import ObservationID, Program


__all__ = [
    'Optimizer',
]


class Optimizer:
    """
    Entrypoint to interact with an BaseOptimizer object.
    All algorithms need to follow the same structure to create a Plan
    """

    def __init__(self, algorithm: BaseOptimizer):
        """
        All sites schedule the same number of nights.
        The number of nights scheduled at one time is determined by the Selection.night_indices, passed
        to the schedule method.
        """
        self.algorithm = algorithm
        self.selection = None
        self.period = None
        self.night_events = None

    def schedule(
        self,
        selection: Selection,
        ongoing: Optional[Mapping[ObservationID, datetime]] = None,
        group_kept: FrozenSet[ObservationID] = frozenset(),
    ) -> List[Plans]:
        """
        The night_indices are guaranteed to be a contiguous, sorted set by Selector.select.
        If they are not, this method will cause problems.

        Args:
            ongoing (Optional[Mapping[ObservationID, datetime]]): observations being executed, with their
                expected end. The plan treats them as done.
            group_kept (FrozenSet[ObservationID]): those of ``ongoing`` whose consecutive AND group the
                plan in effect keeps after them; the whole group is treated as done.
        """
        self.selection = selection
        self.algorithm.setup(selection)
        if ongoing:
            self.algorithm.charge_ongoing(ongoing, group_kept)
        self.night_events = selection.night_events

        # Create set of plans for the amount of nights
        nights = [
            Plans(self.night_events, selection.night_conditions, night_idx)
            for night_idx in self.selection.night_indices
        ]
        self.algorithm.schedule(nights)
        return nights

    def _update_score(self, program: Program) -> None:
        """Update the scores of the incomplete groups in the scheduled program"""
        program_calculations = self.selection.score_program(program)

        for unique_group_id in program_calculations.top_level_groups:
            group_data = program_calculations.group_data_map[unique_group_id]
            group, group_info = group_data
            schedulable_group = self.selection.schedulable_groups[unique_group_id]
            # update scores in schedulable_groups if the group is not completely observed
            if schedulable_group.group.exec_time() >= schedulable_group.group.total_used():
                schedulable_group.group_info.scores = group_info.scores
                schedulable_group.group_info.metrics = group_info.metrics
