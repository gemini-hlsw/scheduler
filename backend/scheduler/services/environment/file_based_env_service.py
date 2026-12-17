# Copyright (c) 2016-2026 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause

import io
from typing import FrozenSet, List

import pandas as pd
from lucupy.minimodel import ALL_SITES, Site

from scheduler.services import logger_factory
from scheduler.services.abstract import DataSource, FileBasedService
from .env_service import EnvService, WeatherChange

__all__ = [
    'FileBasedEnvService',
]

logger = logger_factory.create_logger(__name__)


class FileBasedEnvService(FileBasedService, EnvService):
    """
    An environment service whose data comes from files, as FileBasedResourceService for the
    resources: per site, a weather data CSV and an initial conditions CSV, shipped in
    ``data/<subdir>`` or uploaded.

    The weather data CSV has the columns ``Local_Night, Local_Time, raw_iq, raw_cc[, raw_wv],
    WindDir, WindSpeed``, with UTC offsets on the times. A simulation run reads its weather
    files in the same format (read_weather_csv).
    """

    def __init__(self, sites: FrozenSet[Site] = ALL_SITES, subdir: str = ''):
        super().__init__(sites)
        self._path = FileBasedService.data_dir('environment')
        self._subdir = self._path / subdir

    def load_files(self, site: Site, weather_data: DataSource, initial_conditions: DataSource) -> None:
        """Load a site's weather data and initial conditions."""
        logger.debug(f'Processing weather data for {site.name}...')
        self._site_data[site] = self._read_weather_data(weather_data)
        logger.debug(f'Weather data for {site.name} read in: {len(self._site_data[site])} rows.')

        with self._open_text(initial_conditions) as conditions_file:
            df = pd.read_csv(conditions_file)
            df[EnvService._night_time_col_initial] = pd.to_datetime(
                df[EnvService._night_time_col_initial], errors='coerce', format='%Y-%m-%d'
            )
            self._initial_conditions[site] = df

    def _read_weather_data(self, source: DataSource) -> pd.DataFrame:
        """The weather data of a site, from a weather data CSV."""
        with self._open_text(source) as f:
            df = pd.read_csv(f, skipinitialspace=True)
        df[EnvService._night_time_stamp_col] = pd.to_datetime(df[EnvService._night_time_stamp_col])
        df[EnvService._local_time_stamp_col] = pd.to_datetime(df[EnvService._local_time_stamp_col])
        return df

    @staticmethod
    def read_weather_csv(text: str, site: Site) -> List[WeatherChange]:
        """
        Read a site's weather changes from a weather data CSV, such as one uploaded for a
        simulation run. Nothing is kept in the service.

        Raises:
            ValueError: the CSV is not in the expected format.
        """
        try:
            df = pd.read_csv(io.StringIO(text), skipinitialspace=True)
            required = {
                EnvService._local_time_stamp_col,
                EnvService._iq_col,
                EnvService._cc_col,
                EnvService._wind_dir_col,
                EnvService._wind_speed_col,
            }
            missing = required - set(df.columns)
            if missing:
                raise ValueError(f'missing columns {", ".join(sorted(missing))}')
            changes = []
            for _, row in df.iterrows():
                time = pd.to_datetime(row[EnvService._local_time_stamp_col])
                if time.tzinfo is None:
                    raise ValueError(f'{row[EnvService._local_time_stamp_col]} has no UTC offset')
                changes.append(EnvService._convert_to_change(row, site))
            return changes
        except ValueError as e:
            raise ValueError(f'{site.name} weather CSV: {e}') from e
        except Exception as e:
            raise ValueError(f'{site.name} weather CSV could not be read: {e}') from e
