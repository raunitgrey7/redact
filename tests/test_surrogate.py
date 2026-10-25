"""Surrogates: determinism, per-patient consistency, format preservation and valid check digits."""

from datetime import date

import pytest

from redact import checksums
from redact.dates import STYLES, parse_date, render_date
from redact.schema import Category, Span
from redact.surrogate import SurrogateEngine


@pytest.fixture(scope="module")
def engine() -> SurrogateEngine:
    return SurrogateEngine("unit-secret")


def one(
    engine: SurrogateEngine, text: str, category: Category, key: str = "P1", mode: str = "surrogate"
) -> str:
    out, reps = engine.replace(text, [Span(0, len(text), category)], patient_key=key, mode=mode)
    assert len(reps) == 1
    return out


def test_deterministic_for_same_secret_and_key(engine) -> None:
    assert one(engine, "Rajesh Sharma", Category.NAME) == one(engine, "Rajesh Sharma", Category.NAME)
    assert one(engine, "Rajesh Sharma", Category.NAME) != one(
        SurrogateEngine("other"), "Rajesh Sharma", Category.NAME
    )


def test_names_consistent_across_notes_and_forms(engine) -> None:
    full = one(engine, "Rajesh Kumar Sharma", Category.NAME)
    last_only = one(engine, "Sharma", Category.NAME)
    formal = one(engine, "Sharma, Rajesh", Category.NAME)
    upper = one(engine, "RAJESH SHARMA", Category.NAME)
    first, _, last = full.partition(" ")
    last = full.split()[-1]
    assert last_only == last
    assert formal == f"{last}, {first}"
    assert upper == f"{first} {last}".upper()
    assert full != "Rajesh Kumar Sharma"


def test_initials_and_honorifics_preserved(engine) -> None:
    out = one(engine, "R. K. Sharma", Category.NAME)
    assert out.count(".") == 2 and out.split()[-1] == one(engine, "Sharma", Category.NAME)


def test_different_patients_get_different_offsets(engine) -> None:
    offsets = {engine.day_offset(f"P{i}") for i in range(20)}
    assert len(offsets) > 10
    assert all(30 <= abs(o) <= 365 for o in offsets)


@pytest.mark.parametrize("style", [s for s in STYLES if s not in {"d_mon", "month_d", "month_y", "mon_y"}])
def test_date_shift_preserves_style_and_interval(engine, style: str) -> None:
    a, b = date(2024, 3, 5), date(2024, 3, 19)
    pad = style not in {"month_d_y", "mon_d_y"}
    day_first = not style.startswith("mdy")
    engine = SurrogateEngine("unit-secret", day_first=day_first)
    out_a = one(engine, render_date(a, style, pad), Category.DATE)
    out_b = one(engine, render_date(b, style, pad), Category.DATE)
    pa, pb = parse_date(out_a, day_first=day_first), parse_date(out_b, day_first=day_first)
    assert pa is not None and pa.style == style and pb is not None
    assert (pb.value - pa.value).days == 14
    assert (pa.value - a).days == engine.day_offset("P1")


def test_unparseable_date_is_masked_and_ocr_date_is_normalised(engine) -> None:
    assert one(engine, "15.022019", Category.DATE) == "[DATE]"
    assert parse_date(one(engine, "Jan 2, 20l9", Category.DATE)) is not None


def test_age_collapses_to_hipaa_bucket(engine) -> None:
    assert one(engine, "92", Category.AGE) == "90+"


def test_phone_keeps_format(engine) -> None:
    out = one(engine, "+91 98765 43210", Category.PHONE)
    assert (
        out.startswith("+91 ")
        and out[4] in "6789"
        and len(out) == len("+91 98765 43210")
        and out != "+91 98765 43210"
    )
    out = one(engine, "(617) 555-0142", Category.PHONE)
    assert out[0] == "(" and out[4] == ")" and out[9] == "-"


def test_identifiers_keep_shape_and_valid_check_digits(engine) -> None:
    aadhaar = one(engine, "2363 0000 0000", Category.NATIONAL_ID)
    assert len(aadhaar) == 14 and checksums.verhoeff_valid(aadhaar) and aadhaar != "2363 0000 0000"
    mrn = one(engine, "MR482133907", Category.MRN)
    assert mrn.startswith("MR") and checksums.luhn_valid(mrn[2:])
    udi = one(engine, "(01)00643169007222(21)SN8T4K2M", Category.DEVICE)
    assert udi.startswith("(01)") and checksums.gs1_valid(udi[4:18])
    vin = one(engine, "1HGCM82633A004352", Category.VEHICLE)
    assert len(vin) == 17 and checksums.vin_valid(vin)
    ssn = one(engine, "123-45-6789", Category.NATIONAL_ID)
    assert ssn[0] == "9" and ssn[3] == "-" and ssn[6] == "-"


def test_email_url_ip_are_safe_placeholders(engine) -> None:
    assert one(engine, "rajesh.sharma@gmail.com", Category.EMAIL).endswith("@example.com")
    assert one(engine, "https://portal.apollo.in/p/4821339", Category.URL).startswith(
        "https://example.invalid/"
    )
    assert one(engine, "103.21.58.7", Category.IP).startswith("203.0.113.")


def test_address_keeps_layout(engine) -> None:
    original = "Flat 302, Shanti Apartments, Andheri West, Mumbai - 400058"
    out = one(engine, original, Category.ADDRESS)
    assert (
        out.count(",") == 3
        and out != original
        and out.split(" - ")[-1].isdigit()
        and len(out.split(" - ")[-1]) == 6
    )


def test_mask_and_hash_modes(engine) -> None:
    assert one(engine, "Rajesh Sharma", Category.NAME, mode="mask") == "[NAME]"
    hashed = one(engine, "Rajesh Sharma", Category.NAME, mode="hash")
    assert hashed.startswith("[NAME:") and hashed == one(engine, "Rajesh Sharma", Category.NAME, mode="hash")


def test_patient_key_prefers_mrn(engine) -> None:
    text = "MRN 48213390 Aadhaar 2363 0000 0000"
    spans = [Span(21, 35, Category.NATIONAL_ID), Span(4, 12, Category.MRN)]
    assert engine.derive_patient_key(text, spans) == "48213390"
    assert len(engine.derive_patient_key(text, [])) == 16


def test_replacement_offsets_refer_to_original(engine, sample_note: str) -> None:
    from redact.detectors.rules import RuleDetector
    from redact.ensemble import EnsembleConfig, fuse

    spans = fuse(RuleDetector().detect(sample_note), EnsembleConfig())
    out, reps = engine.replace(sample_note, spans, patient_key="X")
    assert len(reps) == len(spans)
    for rep in reps:
        assert sample_note[rep.start : rep.end] != rep.surrogate or rep.category is Category.AGE
    assert "Rajesh" not in out and "98765" not in out


def test_note_date_order_is_inferred_from_unambiguous_dates(engine) -> None:
    assert engine.note_day_first(["12/25/2023", "03/05/2024"]) is False
    assert engine.note_day_first(["25/12/2023", "03/05/2024"]) is True
    assert engine.note_day_first(["03/05/2024", "5 March 2024"]) is engine.day_first


def test_month_first_note_shifts_ambiguous_dates_correctly(engine) -> None:
    text = "Admitted 12/25/2023, imaging 03/05/2024."
    spans = [Span(9, 19, Category.DATE), Span(29, 39, Category.DATE)]
    out, reps = engine.replace(text, spans, patient_key="US1")
    first, second = (parse_date(r.surrogate, day_first=False) for r in reps)
    assert (second.value - first.value).days == (date(2024, 3, 5) - date(2023, 12, 25)).days
    assert out != text
