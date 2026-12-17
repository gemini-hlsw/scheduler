# Copyright (c) 2016-2026 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause

import bz2
from datetime import date, datetime
from typing import Dict, Final, FrozenSet

import pandas as pd
from lucupy.minimodel import ALL_SITES, Site, VariantSnapshot

from scheduler.services.abstract import DataSource
from .env_service import EnvService
from .file_based_env_service import FileBasedEnvService

__all__ = [
    'OcsEnvService',
]


class OcsEnvService(FileBasedEnvService):
    """
    This is a historical Environment service used for OCS for Validation purposes.

    Its weather data is a pickled pandas data frame per site, processed by the ocs-env-processor
    project at https://github.com/gemini-hlsw/ocs-env-processor, instead of a CSV.
    """

    _MINIMUM_MINUTES_BETWEEN_VARIANTS: Final[int] = 20

    def __init__(self, sites: FrozenSet[Site] = ALL_SITES, subdir: str = 'validation'):
        super().__init__(sites, subdir)
        for site in self._sites:
            site_lc = site.name.lower()
            self.load_files(site, f'{site_lc}_weather_data.pickle.bz2', f'{site_lc}_initial_conditions.csv')

    def _read_weather_data(self, source: DataSource) -> pd.DataFrame:
        """The weather data of a site, from its bz2-compressed pickle."""
        if not isinstance(source, str):
            raise ValueError('The OCS weather data is read from the files shipped with the server.')
        with bz2.BZ2File(self._subdir / source, 'rb') as input_file:
            return pd.read_pickle(input_file)

    def get_variant_changes_for_night(self, site: Site, night_date: date) -> Dict[datetime, VariantSnapshot]:
        """
        The weather changes of the night, leaving out any that comes less than
        _MINIMUM_MINUTES_BETWEEN_VARIANTS after the last one kept.
        """
        df = self._site_data[site]

        # Get all the entries for the given night date.
        filtered_df = df[df[EnvService._night_time_stamp_col].dt.date == night_date]
        variant_list = filtered_df.apply(EnvService._convert_to_variant, axis=1).values.tolist()

        # If there are 0 or 1 entries, just return them.
        if len(variant_list) < 2:
            return {dt: v for dt, v in variant_list}

        # If there are 2 or more variants, filter out the ones that are too close together
        # Make sure the list is sorted by time
        variant_list.sort(key=lambda x: x[0])
        variant_dict = {}
        last_variant = variant_list[0]
        variant_dict[last_variant[0]] = last_variant[1]
        for dt, v in variant_list[1:]:
            if (dt - last_variant[0]).total_seconds() / 60.0 > self._MINIMUM_MINUTES_BETWEEN_VARIANTS:
                variant_dict[dt] = v
                last_variant = (dt, v)

        return variant_dict
