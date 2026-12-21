from datetime import date

import pytest

from frontdesk.pricing import percent_of, quote

MONDAY = date(2027, 1, 25)
FRIDAY = date(2027, 1, 29)


def test_weekday_stay(seaside):
    q = quote(seaside, "double", MONDAY, date(2027, 1, 27))  # Mon + Tue nights
    assert q.nights == 2
    assert q.room_total == 2 * 450000
    assert q.tax == 108000            # 12%
    assert q.total == 1008000         # Rs 10,080
    assert q.first_night == 504000    # Rs 4,500 + 12%


def test_friday_and_saturday_nights_cost_more(seaside):
    q = quote(seaside, "single", FRIDAY, date(2027, 1, 31))  # Fri + Sat nights
    assert q.room_total == 2 * 360000  # Rs 3,000 + 20% each


def test_sunday_night_is_not_a_weekend_night(seaside):
    q = quote(seaside, "single", date(2027, 1, 31), date(2027, 2, 1))
    assert q.room_total == 300000


def test_hotel_without_surcharge(alpine):
    q = quote(alpine, "double", FRIDAY, date(2027, 1, 30))
    assert q.room_total == 14000
    assert q.total == 15400  # 10% tax


def test_percent_rounds_half_up():
    assert percent_of(5, 10) == 1    # 0.5 -> 1
    assert percent_of(4, 10) == 0    # 0.4 -> 0


@pytest.mark.parametrize("check_out", [MONDAY, date(2027, 1, 24)], ids=["same-day", "before"])
def test_check_out_must_be_after_check_in(seaside, check_out):
    with pytest.raises(ValueError):
        quote(seaside, "double", MONDAY, check_out)
