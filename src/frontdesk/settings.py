"""Load and check a hotel's settings file (decisions D-02, D-22).

A settings file is TOML. We read it with `tomllib`, which ships with Python,
then turn it into frozen dataclasses so the rest of the code gets typed,
read-only values instead of raw dictionaries.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path


class SettingsError(ValueError):
    """Raised when a settings file is missing a value or has a bad one."""


@dataclass(frozen=True)
class RoomType:
    code: str
    name: str
    capacity: int          # most guests allowed in one room
    count: int             # how many rooms of this type the hotel has
    nightly_rate: int      # in minor units (paise, cents), see D-23


@dataclass(frozen=True)
class HotelSettings:
    code: str
    name: str
    booking_prefix: str
    currency: str
    minor_units: int
    check_in_time: str
    check_out_time: str
    tax_percent: int
    weekend_surcharge_percent: int
    free_cancel_hours: int
    late_charge_nights: int
    staff_only: tuple[str, ...]
    facts: tuple[tuple[str, str], ...]  # (topic, answer) pairs the agent may tell guests
    room_types: tuple[RoomType, ...]

    def room(self, code: str) -> RoomType:
        for room in self.room_types:
            if room.code == code:
                return room
        raise KeyError(f"unknown room type: {code}")


def _require(table: dict, key: str, where: str):
    if key not in table:
        raise SettingsError(f"missing '{key}' in [{where}]")
    return table[key]


def _int(table: dict, key: str, where: str, minimum: int = 0) -> int:
    value = _require(table, key, where)
    # bool is a subclass of int in Python, so reject it explicitly.
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise SettingsError(f"'{key}' in [{where}] must be a whole number >= {minimum}")
    return value


def _facts(table: dict) -> tuple[tuple[str, str], ...]:
    for topic, answer in table.items():
        if not isinstance(answer, str) or not answer.strip():
            raise SettingsError(f"'{topic}' in [facts] must be text")
    return tuple((topic.replace("_", " "), answer.strip()) for topic, answer in table.items())


def load_settings(path: str | Path) -> HotelSettings:
    with open(path, "rb") as f:
        raw = tomllib.load(f)

    hotel = _require(raw, "hotel", "file")
    pricing = _require(raw, "pricing", "file")
    cancel = _require(raw, "cancellation", "file")
    escalation = raw.get("escalation", {})
    minor_units = _int(hotel, "minor_units", "hotel", minimum=1)

    rooms_raw = _require(raw, "room_types", "file")
    if not rooms_raw:
        raise SettingsError("at least one [[room_types]] entry is needed")
    rooms = []
    for i, r in enumerate(rooms_raw):
        where = f"room_types #{i + 1}"
        rooms.append(
            RoomType(
                code=_require(r, "code", where),
                name=_require(r, "name", where),
                capacity=_int(r, "capacity", where, minimum=1),
                count=_int(r, "count", where, minimum=1),
                nightly_rate=_int(r, "nightly_rate", where, minimum=1) * minor_units,
            )
        )
    codes = [r.code for r in rooms]
    if len(codes) != len(set(codes)):
        raise SettingsError("room type codes must be unique")

    return HotelSettings(
        code=_require(hotel, "code", "hotel"),
        name=_require(hotel, "name", "hotel"),
        booking_prefix=_require(hotel, "booking_prefix", "hotel"),
        currency=_require(hotel, "currency", "hotel"),
        minor_units=minor_units,
        check_in_time=_require(hotel, "check_in_time", "hotel"),
        check_out_time=_require(hotel, "check_out_time", "hotel"),
        tax_percent=_int(pricing, "tax_percent", "pricing"),
        weekend_surcharge_percent=_int(pricing, "weekend_surcharge_percent", "pricing"),
        free_cancel_hours=_int(cancel, "free_until_hours", "cancellation"),
        late_charge_nights=_int(cancel, "late_charge_nights", "cancellation"),
        staff_only=tuple(escalation.get("staff_only", [])),
        facts=_facts(raw.get("facts", {})),
        room_types=tuple(rooms),
    )
