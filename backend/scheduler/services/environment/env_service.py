# Copyright (c) 2016-2026 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Dict, Final, FrozenSet, Optional, Tuple

import astropy.units as u
import pandas as pd
from astropy.coordinates import Angle
from lucupy.minimodel import ALL_SITES, CloudCover, ImageQuality, Site, VariantSnapshot, WaterVapor

from scheduler.services.abstract import ExternalService

__all__ = [
    'EnvService',
    'WeatherChange',
]


@dataclass(frozen=True)
class WeatherChange:
    """
    The weather at a site from a given time on.

    Attributes:
        site (Site): Where.
        time (datetime): When, timezone aware.
        variant (VariantSnapshot): The conditions from then on.
        local_night (Optional[date]): The night the data says it belongs to, if known.
    """

    site: Site
    time: datetime
    variant: VariantSnapshot
    local_night: Optional[date] = None


# Note: ExternalService makes this a Singleton.
class EnvService(ExternalService):
    """
    The environment of each site: its weather over a night, as a series of changes, and the
    conditions a night starts with.

    It holds the data per site and answers the queries; subclasses load the data
    (FileBasedEnvService, from files).
    """

    # The columns of the weather data.
    _night_time_stamp_col: Final[str] = 'Local_Night'
    _local_time_stamp_col: Final[str] = 'Local_Time'
    _cc_col: Final[str] = 'raw_cc'
    _iq_col: Final[str] = 'raw_iq'
    _wv_col: Final[str] = 'raw_wv'
    _wind_speed_col: Final[str] = 'WindSpeed'
    _wind_dir_col: Final[str] = 'WindDir'

    # The columns of the initial conditions.
    _night_time_col_initial: Final[str] = 'UT'
    _cc_col_initial: Final[str] = 'CC'
    _iq_col_initial: Final[str] = 'IQ'
    _wv_col_initial: Final[str] = 'WV'

    def __init__(self, sites: FrozenSet[Site] = ALL_SITES):
        self._sites = sites

        # The data per site. The pandas data structure is too complicated to fully represent.
        self._site_data: Dict[Site, pd.DataFrame] = {}
        self._initial_conditions: Dict[Site, pd.DataFrame] = {}

    @staticmethod
    def _convert_to_variant(row) -> Tuple[datetime, VariantSnapshot]:
        """
        Given a pandas row from the weather data, turn it into a Variant object.
        """
        timestamp = pd.Timestamp(row[EnvService._local_time_stamp_col]).to_pydatetime()
        iq = ImageQuality(float(row[EnvService._iq_col]))
        cc = CloudCover(float(row[EnvService._cc_col]))
        # Not every weather data file has water vapor: assume the worst (WV ANY) when it is missing.
        raw_wv = row.get(EnvService._wv_col)
        wv = WaterVapor(1.0 if raw_wv is None or pd.isna(raw_wv) else float(raw_wv))
        wind_dir = Angle(float(row[EnvService._wind_dir_col]), unit=u.deg)
        wind_spd = float(row[EnvService._wind_speed_col]) * (u.m / u.s)

        variant_change = VariantSnapshot(iq=iq, cc=cc, wv=wv, wind_dir=wind_dir, wind_spd=wind_spd)
        return timestamp, variant_change

    @staticmethod
    def _convert_to_change(row, site: Site) -> WeatherChange:
        """Given a pandas row from the weather data, turn it into a WeatherChange of the site."""
        timestamp, variant = EnvService._convert_to_variant(row)
        night = row.get(EnvService._night_time_stamp_col)
        local_night = None if night is None or pd.isna(night) else pd.Timestamp(night).date()
        return WeatherChange(site=site, time=timestamp, variant=variant, local_night=local_night)

    def get_variant_changes_for_night(self, site: Site, night_date: date) -> Dict[datetime, VariantSnapshot]:
        """
        Return the weather variant.
        This should be site-based and time-based.
        times should be a contiguous set of times, but we do not force this.
        """
        df = self._site_data[site]
        # Get all the entries for the given night date.
        filtered_df = df[df[EnvService._night_time_stamp_col].dt.date == night_date]
        variant_list = filtered_df.apply(EnvService._convert_to_variant, axis=1).values.tolist()
        return {dt: v for dt, v in variant_list}

    def weather_changes(self, site: Site) -> list[WeatherChange]:
        """Every weather change of the site's data, in time order."""
        df = self._site_data.get(site)
        if df is None:
            return []
        changes = [EnvService._convert_to_change(row, site) for _, row in df.iterrows()]
        return sorted(changes, key=lambda c: c.time)

    def get_initial_conditions(self, site: Site, night_date: date) -> Optional[VariantSnapshot]:
        ut_night_date = night_date + timedelta(days=1)

        df = self._initial_conditions.get(site)
        if df is None or df.empty:
            return None

        filtered_df = df[df[EnvService._night_time_col_initial].dt.date == ut_night_date]
        if filtered_df.empty:
            return None

        df_iq = filtered_df[EnvService._iq_col_initial].iloc[0]
        iq = (
            ImageQuality(0.7)
            if df_iq == 'na'
            else (ImageQuality(int(df_iq) / 100) if df_iq != 'ANY' else ImageQuality(1.0))
        )
        df_cc = filtered_df[EnvService._cc_col_initial].iloc[0]
        cc = CloudCover(0.7) if df_cc == 'na' else (CloudCover(int(df_cc) / 100) if df_cc != 'ANY' else CloudCover(1.0))
        # WV is often left blank or marked 'na' in the initial conditions: treat anything but a bin as WV ANY.
        df_wv = str(filtered_df[EnvService._wv_col_initial].iloc[0])
        wv = WaterVapor(int(df_wv) / 100) if df_wv.isdigit() else WaterVapor(1.0)

        return VariantSnapshot(iq=iq, cc=cc, wv=wv, wind_dir=Angle(292, unit=u.deg), wind_spd=3 * (u.m / u.s))
