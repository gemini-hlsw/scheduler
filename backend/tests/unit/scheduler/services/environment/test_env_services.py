# Copyright (c) 2016-2026 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
"""The environment services read their weather from files shipped with the server, or uploaded."""

from datetime import date, datetime, timedelta, timezone
from io import BytesIO

import pytest
from lucupy.minimodel import Site

from scheduler.services.abstract import FileBasedService
from scheduler.services.environment import FileBasedEnvService, OpsEnvService, SimEnvService

_WEATHER = b"""Local_Night,Local_Time,raw_iq,raw_cc,raw_wv,WindDir,WindSpeed
2024-09-30 12:00:00-10:00, 2024-09-30 23:30:00-10:00, 0.20, 0.50, 0.80, 180, 5.0
2024-09-30 12:00:00-10:00, 2024-10-01 03:30:00-10:00, 0.70, 0.80, , 190, 6.0
2024-10-01 12:00:00-10:00, 2024-10-01 22:00:00-10:00, 1.00, 1.00, 1.00, 200, 7.0
"""

_INITIAL = b"""UT,IQ,CC,WV
2024-10-01,70,50,na
"""

_HST = timezone(timedelta(hours=-10))


class _UploadedEnvService(FileBasedEnvService):
    """An environment service of uploaded files, as the resource service has (FileResourceService)."""

    def __init__(self):
        super().__init__(frozenset({Site.GN}))
        self.load_files(Site.GN, BytesIO(_WEATHER), BytesIO(_INITIAL))


def test_uploaded_files_give_a_nights_weather():
    env = _UploadedEnvService()

    changes = env.get_variant_changes_for_night(Site.GN, date(2024, 9, 30))

    assert list(changes) == [datetime(2024, 9, 30, 23, 30, tzinfo=_HST), datetime(2024, 10, 1, 3, 30, tzinfo=_HST)]
    first, second = changes.values()
    assert (first.iq.value, first.cc.value, first.wv.value) == (0.2, 0.5, 0.8)
    # A blank WV: WV ANY.
    assert second.wv.value == 1.0


def test_uploaded_files_give_the_conditions_a_night_starts_with():
    initial = _UploadedEnvService().get_initial_conditions(Site.GN, date(2024, 9, 30))

    assert (initial.iq.value, initial.cc.value, initial.wv.value) == (0.7, 0.5, 1.0)


def test_every_change_of_a_site_is_given_in_time_order():
    changes = _UploadedEnvService().weather_changes(Site.GN)

    assert [c.local_night for c in changes] == [date(2024, 9, 30), date(2024, 9, 30), date(2024, 10, 1)]
    assert changes == sorted(changes, key=lambda c: c.time)
    assert _UploadedEnvService().weather_changes(Site.GS) == []


@pytest.mark.parametrize("service", [SimEnvService, OpsEnvService])
def test_the_shipped_files_are_read_for_both_sites(service):
    env = service()

    for site in (Site.GN, Site.GS):
        assert env.weather_changes(site)


def test_a_missing_shipped_file_is_reported():
    class _Missing(FileBasedService):
        _subdir = FileBasedService.data_dir("environment") / "nowhere"

    with pytest.raises(FileNotFoundError):
        with _Missing()._open_text("gn_weather_data.csv"):
            pass


def test_an_uploaded_file_is_read_as_text():
    with FileBasedService()._open_text(BytesIO(b"a,b\n1,2\n")) as f:
        assert f.read() == "a,b\n1,2\n"
