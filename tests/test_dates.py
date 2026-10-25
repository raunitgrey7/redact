"""Date rendering, parsing and shifting for every supported style."""

from datetime import date

import pytest

from redact.dates import PARTIAL_STYLES, STYLES, parse_date, render_date, shift_date

D = date(2024, 3, 5)


@pytest.mark.parametrize("style", STYLES)
def test_render_parse_round_trip(style: str) -> None:
    pad = style not in {"month_d_y", "mon_d_y", "month_d"}
    rendered = render_date(D, style, pad)
    parsed = parse_date(rendered, day_first=not style.startswith("mdy"), reference_year=2024)
    assert parsed is not None and parsed.style == style
    if style in PARTIAL_STYLES:
        assert parsed.value.month == D.month
    else:
        assert parsed.value == D
    assert shift_date(parsed, 0) == rendered


def test_shift_keeps_style_and_padding() -> None:
    parsed = parse_date("05/03/2024")
    assert shift_date(parsed, -40) == "25/01/2024"
    parsed = parse_date("March 5, 2024")
    assert shift_date(parsed, 30) == "April 4, 2024"
    parsed = parse_date("5th March 2024")
    assert shift_date(parsed, 27) == "1st April 2024"


def test_ambiguous_numeric_order_follows_preference() -> None:
    assert parse_date("03/05/2024", day_first=True).value == date(2024, 5, 3)
    assert parse_date("03/05/2024", day_first=False).value == date(2024, 3, 5)
    assert parse_date("25/12/2023", day_first=False).value == date(2023, 12, 25)


@pytest.mark.parametrize("text", ["13/13/2020", "BP 120/80", "2019", "31/02/2021", "hello", "99.99.9999"])
def test_non_dates_do_not_parse(text: str) -> None:
    assert parse_date(text) is None


def test_two_digit_year_pivot() -> None:
    assert parse_date("12/03/24").value.year == 2024
    assert parse_date("12/03/61").value.year == 1961


def test_partial_dates_anchor_to_reference_year() -> None:
    parsed = parse_date("12 Mar", reference_year=2021)
    assert parsed.value == date(2021, 3, 12) and parsed.style == "d_mon"
    assert shift_date(parsed, 10) == "22 Mar"
