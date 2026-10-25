"""Rule detector: one positive and the matching negative for each category, plus distractors."""

import pytest

from redact.schema import Category


def found(rules, text: str, category: Category, fragment: str, min_conf: float = 0.5) -> bool:
    return any(
        s.category is category and text[s.start : s.end] == fragment and s.confidence >= min_conf
        for s in rules.detect(text)
    )


@pytest.mark.parametrize(
    ("text", "category", "fragment"),
    [
        ("Phone: +91 98765 43210", Category.PHONE, "+91 98765 43210"),
        ("Tel: (617) 555-0142", Category.PHONE, "(617) 555-0142"),
        ("call 011-2659 1234 for appointments", Category.PHONE, "011-2659 1234"),
        ("Email: rajesh.sharma@gmail.com", Category.EMAIL, "rajesh.sharma@gmail.com"),
        ("portal https://portal.apollo.in/p/4821339.", Category.URL, "https://portal.apollo.in/p/4821339"),
        ("joined from IP 103.21.58.7 today", Category.IP, "103.21.58.7"),
        ("DOB: 12/03/1932", Category.DATE, "12/03/1932"),
        ("seen on 2024-03-12", Category.DATE, "2024-03-12"),
        ("presented on 5 March 2024 with", Category.DATE, "5 March 2024"),
        ("Dictated: Mar 5, 2024", Category.DATE, "Mar 5, 2024"),
        ("review on 12 Mar.", Category.DATE, "12 Mar"),
        ("next visit March 2025", Category.DATE, "March 2025"),
        ("reviewed 05.03.2024.", Category.DATE, "05.03.2024"),
        ("a 92-year-old woman", Category.AGE, "92"),
        ("Age/Sex: 94/F", Category.AGE, "94"),
        ("the patient, aged 101, was", Category.AGE, "101"),
        ("Aadhaar: 2363 0000 0000", Category.NATIONAL_ID, "2363 0000 0000"),
        ("SSN: 123-45-6789", Category.NATIONAL_ID, "123-45-6789"),
        ("MRN: MR482133907", Category.MRN, "MR482133907"),
        ("UHID: 48213390", Category.MRN, "48213390"),
        ("Hosp. No.: AIIMS/2024/048213", Category.MRN, "AIIMS/2024/048213"),
        ("Policy No.: ABHI/2019/96425268", Category.HEALTH_PLAN, "ABHI/2019/96425268"),
        ("insurer PMJAY-DL-4821339077", Category.HEALTH_PLAN, "PMJAY-DL-4821339077"),
        ("Member ID: XQW123456789", Category.HEALTH_PLAN, "XQW123456789"),
        ("Account No.: 0048213390", Category.ACCOUNT, "0048213390"),
        ("Bill No.: IP/2024/004821", Category.ACCOUNT, "IP/2024/004821"),
        ("Reg. No. DMC/R/12345", Category.LICENSE, "DMC/R/12345"),
        ("NPI 1234567893", Category.LICENSE, "1234567893"),
        ("DEA AB1234563", Category.LICENSE, "AB1234563"),
        ("vehicle MH 12 DE 1433 towed", Category.VEHICLE, "MH 12 DE 1433"),
        ("VIN 1HGCM82633A004352", Category.VEHICLE, "1HGCM82633A004352"),
        ("serial PM-4471-8821", Category.DEVICE, "PM-4471-8821"),
        ("UDI (01)00643169007222(21)SN8T4K2M", Category.DEVICE, "(01)00643169007222(21)SN8T4K2M"),
        ("S/N PZK612345S", Category.DEVICE, "PZK612345S"),
        ("Patient Name: Rajesh Kumar Sharma\nMRN: 1", Category.NAME, "Rajesh Kumar Sharma"),
        ("seen by Dr. Anita Desai on arrival", Category.NAME, "Anita Desai"),
        ("Pt. Name: Chatterjee, Senthil\nCR No.: 59594187", Category.NAME, "Chatterjee, Senthil"),
        ("Her sister, Kamla Parikh (30 years), confirms", Category.NAME, "Kamla Parikh"),
        ("Senthil Chatterjee is a 46-year-old female", Category.NAME, "Senthil Chatterjee"),
        ("NAME: ADITI BOSE\nMEDICAL RECORD NO.: 1", Category.NAME, "ADITI BOSE"),
        (
            "Address: Flat 302, Shanti Apartments, Andheri West, Mumbai - 400058\nPhone",
            Category.ADDRESS,
            "Flat 302, Shanti Apartments, Andheri West, Mumbai - 400058",
        ),
        (
            "Lives at 221 Baker Street, Apt 4B, Boston, MA 02115 with his wife.",
            Category.ADDRESS,
            "221 Baker Street, Apt 4B, Boston, MA 02115",
        ),
        ("a 54-year-old male from Madurai who", Category.ADDRESS, "Madurai"),
    ],
)
def test_positive_detections(rules, text: str, category: Category, fragment: str) -> None:
    assert found(rules, text, category, fragment), [
        (text[s.start : s.end], str(s.category), s.confidence) for s in rules.detect(text)
    ]


@pytest.mark.parametrize(
    ("text", "category"),
    [
        ("BP 120/80 mmHg, HR 92/min", Category.DATE),
        ("BP 120/80 mmHg, HR 92/min", Category.AGE),
        ("Temp 101 F, SpO2 96%", Category.AGE),
        ("a 67-year-old man", Category.AGE),
        ("diagnosed with diabetes in 2019", Category.DATE),
        ("Metformin 500 mg twice daily", Category.NAME),
        ("Murphy's sign negative. Glasgow Coma Scale 15.", Category.NAME),
        ("transferred from Henry Ford Hospital", Category.NAME),
        ("admitted to Sir Ganga Ram Hospital", Category.NAME),
        ("version 1.2.3 of the software", Category.IP),
        ("TLC 12000/cumm, Platelets 2.1 lakh", Category.PHONE),
        ("ICD-10 E11.9, CPT 99223", Category.MRN),
        ("RADIOLOGY REPORT\nAll India Institute", Category.NAME),
        ("MEDICAL RECORD NO.: 123", Category.NAME),
    ],
)
def test_negative_detections(rules, text: str, category: Category) -> None:
    hits = [s for s in rules.detect(text) if s.category is category and s.confidence >= 0.5]
    assert not hits, [(text[s.start : s.end], s.confidence, s.source) for s in hits]


def test_checksum_changes_confidence(rules) -> None:
    from redact.checksums import verhoeff_check_digit

    body = "23630000000"
    good = body + verhoeff_check_digit(body)
    bad = body + str((int(verhoeff_check_digit(body)) + 1) % 10)
    valid = rules.detect(f"number {good[:4]} {good[4:8]} {good[8:]} noted")
    invalid = rules.detect(f"number {bad[:4]} {bad[4:8]} {bad[8:]} noted")
    assert max(s.confidence for s in valid if s.category is Category.NATIONAL_ID) >= 0.9
    assert all(s.confidence < 0.5 for s in invalid if s.category is Category.NATIONAL_ID)


def test_ssn_invalid_area_rejected(rules) -> None:
    assert not any(
        s.category is Category.NATIONAL_ID
        for s in rules.detect("ref 000-45-6789 and 666-12-3456 and 987-65-4321")
    )


def test_ocr_damaged_date_still_matches(rules) -> None:
    text = "Admitted on l2/O3/2O24 for review"
    assert found(rules, text, Category.DATE, "l2/O3/2O24")


def test_label_context_raises_phone_confidence(rules) -> None:
    labelled = [s for s in rules.detect("Phone: 617-555-0142") if s.category is Category.PHONE][0]
    bare = [s for s in rules.detect("ref 617-555-0142") if s.category is Category.PHONE][0]
    assert labelled.confidence > bare.confidence


def test_url_strips_trailing_punctuation(rules) -> None:
    text = "see (www.mychart.example.org/visit/8821)."
    assert found(rules, text, Category.URL, "www.mychart.example.org/visit/8821")


def test_two_line_address_after_label(rules) -> None:
    text = "Address:\n14-B, Lajpat Nagar II\nNew Delhi - 110024, Delhi\nPhone: 1"
    assert found(rules, text, Category.ADDRESS, "14-B, Lajpat Nagar II\nNew Delhi - 110024, Delhi")


def test_rule_sources_are_named(rules, sample_note: str) -> None:
    spans = rules.detect(sample_note)
    assert spans and all(s.source.startswith("rule:") for s in spans)
    assert len({(s.start, s.end, s.category) for s in spans}) == len(spans)


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("Dr. Jessica Ward\nNeurology\nReg. No. 25956", "Jessica Ward"),
        ("reviewed with Dr. Arthur Ward: bilateral effusion", "Arthur Ward"),
        ("Pt A. S. Chatterjee, MRN MR817482771", "A. S. Chatterjee"),
        ("follow up with Dr. Sakshi\nBose.\nNext visit in March", "Sakshi\nBose"),
        ("This is to certify that Arthur Moore, aged 63 years", "Arthur Moore"),
        ("PMJAY-WB-7640144543.\nDr. Ashwin Roy, Endocrinology\nTata Memorial Hospital", "Ashwin Roy"),
        ("DR. SHOBHA RASTOGI, ORTHOPAEDICS\nNARAYANA HEALTH CITY", "SHOBHA RASTOGI"),
        ("Mr Ward was seen in clinic", "Ward"),
    ],
)
def test_name_rule_regressions(rules, text: str, fragment: str) -> None:
    assert found(rules, text, Category.NAME, fragment), [
        (text[s.start : s.end], str(s.category)) for s in rules.detect(text)
    ]


def test_ambiguous_surname_followed_by_number_is_not_a_name(rules) -> None:
    text = "Report to Ward 7, bed 12 between 9 and 11 am"
    assert not [s for s in rules.detect(text) if s.category is Category.NAME and s.confidence >= 0.5]


def test_zip_anchor_needs_a_real_state_code(rules) -> None:
    text = "LIVES AT 14, GANDHI NAGAR, KARNAL. CAN BE REACHED ON 67548 70133."
    addresses = [text[s.start : s.end] for s in rules.detect(text) if s.category is Category.ADDRESS]
    assert addresses == ["14, GANDHI NAGAR, KARNAL"]
