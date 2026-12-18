# Copyright (c) 2016-2026 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause

"""Each mode dispatches to its builder and origin; operation and simulation run a real-time process."""

from unittest.mock import MagicMock

import pytest

from scheduler.core.builder import OperationBuilder, SimulationBuilder, ValidationBuilder
from scheduler.core.builder.modes import (
    REALTIME_MODES,
    SchedulerModes,
    dispatch_with,
)
from scheduler.core.sources.origins import OcsOrigin, OpsOrigin, SimOrigin


@pytest.mark.parametrize(
    "mode, builder, origin",
    [
        (SchedulerModes.OPERATION, OperationBuilder, OpsOrigin),
        (SchedulerModes.SIMULATION, SimulationBuilder, SimOrigin),
        (SchedulerModes.VALIDATION, ValidationBuilder, OcsOrigin),
    ],
)
def test_dispatch_follows_the_mode_it_is_given(mode, builder, origin):
    sources = MagicMock()
    assert isinstance(dispatch_with(sources, None, mode), builder)
    assert isinstance(sources.set_origin.call_args.args[0], origin)


def test_realtime_modes_are_operation_and_simulation():
    assert REALTIME_MODES == {SchedulerModes.OPERATION, SchedulerModes.SIMULATION}
