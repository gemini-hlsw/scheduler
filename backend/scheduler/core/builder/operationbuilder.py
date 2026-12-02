# Copyright (c) 2016-2024 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause

from typing import final

from .gppbuilder import GppBuilder


__all__ = [
    'OperationBuilder',
]


@final
class OperationBuilder(GppBuilder):
    """Operation mode schedules the live nights from GPP data, with the OPS resource and
    environment services (see GppBuilder)."""
