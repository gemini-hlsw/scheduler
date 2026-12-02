# Copyright (c) 2016-2024 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause

from typing import final

from .gppbuilder import GppBuilder


__all__ = [
    'SimulationBuilder',
]


@final
class SimulationBuilder(GppBuilder):
    """Simulation mode predicts future plans from current GPP data, with the SIM resource and
    environment services. Builds exactly as operation does for now (see GppBuilder)."""
