import pytest

from frontdesk.settings import SettingsError, load_settings


def test_rates_are_converted_to_minor_units(seaside):
    assert seaside.room("double").nightly_rate == 4500 * 100  # rupees -> paise


def test_two_hotels_really_differ(seaside, alpine):
    assert seaside.currency != alpine.currency
    assert seaside.tax_percent != alpine.tax_percent
    assert seaside.free_cancel_hours != alpine.free_cancel_hours


def test_unknown_room_type_raises(seaside):
    with pytest.raises(KeyError):
        seaside.room("penthouse")


GOOD = """
[hotel]
code = "t"
name = "T"
booking_prefix = "T"
currency = "USD"
minor_units = 100
check_in_time = "14:00"
check_out_time = "11:00"
[pricing]
tax_percent = 5
weekend_surcharge_percent = 0
[cancellation]
free_until_hours = 24
late_charge_nights = 1
[[room_types]]
code = "a"
name = "A"
capacity = 2
count = 1
nightly_rate = 100
"""


def write(tmp_path, text):
    path = tmp_path / "hotel.toml"
    path.write_text(text)
    return path


def test_facts_are_optional_and_keep_their_order(tmp_path):
    assert load_settings(write(tmp_path, GOOD)).facts == ()
    with_facts = GOOD + '[facts]\nfront_desk = "Open"\nwifi = "Free"\n'
    assert load_settings(write(tmp_path, with_facts)).facts == (("front desk", "Open"), ("wifi", "Free"))


def test_minimal_file_loads(tmp_path):
    assert load_settings(write(tmp_path, GOOD)).room("a").nightly_rate == 10000


@pytest.mark.parametrize(
    "broken, message",
    [
        (GOOD.replace('currency = "USD"\n', ""), "currency"),
        (GOOD.replace("count = 1", "count = 0"), "count"),
        (GOOD.replace("capacity = 2", "capacity = true"), "capacity"),
        (GOOD.replace("tax_percent = 5", 'tax_percent = "5"'), "tax_percent"),
        (GOOD + GOOD[GOOD.index("[[room_types]]"):], "unique"),
        (GOOD + "[facts]\nwifi = true\n", "wifi"),
        (GOOD + '[facts]\nwifi = " "\n', "wifi"),
    ],
    ids=["missing-currency", "zero-rooms", "bool-capacity", "text-tax", "duplicate-room", "fact-not-text", "empty-fact"],
)
def test_bad_settings_are_rejected(tmp_path, broken, message):
    with pytest.raises(SettingsError, match=message):
        load_settings(write(tmp_path, broken))
