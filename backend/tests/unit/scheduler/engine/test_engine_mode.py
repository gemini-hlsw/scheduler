# Copyright (c) 2016-2024 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
"""The batch Engine builds each run in that run's mode, not the server's."""

from unittest.mock import MagicMock, patch

import pytest

from scheduler.core.builder.modes import SchedulerModes
from scheduler.engine.engine import Engine


@pytest.mark.parametrize("mode", [SchedulerModes.VALIDATION, SchedulerModes.SIMULATION])
def test_the_engine_builds_with_the_runs_mode(mode):
    params = MagicMock()
    params.mode = mode
    engine = Engine(params)

    class _Stop(Exception):
        pass

    with (
        patch("scheduler.engine.engine.EventQueue"),
        patch("scheduler.engine.engine.dispatch_with", side_effect=_Stop) as dispatch,
    ):
        with pytest.raises(_Stop):
            engine.build()

    assert dispatch.call_args.args[2] is mode
