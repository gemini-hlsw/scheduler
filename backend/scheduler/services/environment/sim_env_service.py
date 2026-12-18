# Copyright (c) 2016-2026 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause

from typing import FrozenSet, final

from lucupy.minimodel import ALL_SITES, Site

from .file_based_env_service import FileBasedEnvService

__all__ = [
    'SimEnvService',
]


@final
class SimEnvService(FileBasedEnvService):
    """
    This is a mock Environment service used for GPP simulation purposes.
    It reads the weather data and initial conditions shipped in ``data/simulation``.
    """

    def __init__(self, sites: FrozenSet[Site] = ALL_SITES, subdir: str = 'simulation'):
        super().__init__(sites, subdir)
        for site in self._sites:
            site_lc = site.name.lower()
            self.load_files(site, f'{site_lc}_weather_data.csv', f'{site_lc}_initial_conditions.csv')
