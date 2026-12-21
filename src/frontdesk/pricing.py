"""Work out what a stay costs (decision D-23: money is whole minor units).

All maths is on integers, so there are no float rounding errors like
0.1 + 0.2 = 0.30000000000000004. Percentages round half up to the nearest
minor unit (paise, cents).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

from .settings import HotelSettings

FRIDAY, SATURDAY = 4, 5  # date.weekday(): Monday is 0


def percent_of(amount: int, percent: int) -> int:
    """`percent`% of `amount`, rounded half up, in whole minor units."""
    return (amount * percent + 50) // 100


@dataclass(frozen=True)
class Quote:
    nights: int
    room_total: int    # before tax
    tax: int
    total: int         # what the guest pays


def nights_between(check_in: date, check_out: date) -> list[date]:
    """Each night of the stay, named by the date it starts on."""
    if check_out <= check_in:
        raise ValueError("check-out must be after check-in")
    return [check_in + timedelta(days=i) for i in range((check_out - check_in).days)]


def night_price(settings: HotelSettings, room_code: str, night: date) -> int:
    rate = settings.room(room_code).nightly_rate
    if night.weekday() in (FRIDAY, SATURDAY):
        rate += percent_of(rate, settings.weekend_surcharge_percent)
    return rate


def quote(settings: HotelSettings, room_code: str, check_in: date, check_out: date) -> Quote:
    prices = [night_price(settings, room_code, n) for n in nights_between(check_in, check_out)]
    room_total = sum(prices)
    tax = percent_of(room_total, settings.tax_percent)
    return Quote(
        nights=len(prices),
        room_total=room_total,
        tax=tax,
        total=room_total + tax,
    )


def late_cancel_charge(settings: HotelSettings, room_code: str, check_in: date, check_out: date) -> int:
    """What the hotel keeps for a late cancellation: the first N nights, with tax.

    N comes from the settings (`late_charge_nights`). A stay shorter than N
    nights is charged in full, never more.
    """
    nights = nights_between(check_in, check_out)[: settings.late_charge_nights]
    subtotal = sum(night_price(settings, room_code, n) for n in nights)
    return subtotal + percent_of(subtotal, settings.tax_percent)
