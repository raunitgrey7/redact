# redact

[![ci](https://github.com/raunitgrey7/redact/actions/workflows/ci.yml/badge.svg)](https://github.com/raunitgrey7/redact/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Clinical text de-identification for Indian and Western hospital notes. A rules engine (regular
expressions, check digits, dictionaries) and a CRF sequence model trained on a seeded synthetic corpus
are fused with per-category confidence; an optional spaCy detector is measured alongside. Detected
PHI is replaced by format-preserving surrogates with per-patient date shifting, and a strict mode
trades a measured amount of over-redaction for coverage. The benchmark reports span-level precision,
recall, leakage and over-redaction for each HIPAA identifier category. Everything runs on a laptop
CPU with no API key and no network.

![The redact dashboard: note input, detected spans and the held-out benchmark table](docs/dashboard.png)

## What it does

Input (`note.txt`):

```
Patient Name: Rajesh Kumar Sharma
MRN: MR482133907
DOB: 12/03/1932   Age/Sex: 92/M
Phone: +91 98765 43210
Aadhaar: 2363 0000 0000
Mr Sharma presented on 5 March 2024 and was discharged on 19/03/2024.
```

`REDACT_SECRET=readme-example uv run redact redact note.txt` prints:

```
Patient Name: Rohan Rajan Sastry
MRN: MR098985880
DOB: 08/10/1932   Age/Sex: 90+/M
Phone: +91 86101 62038
Aadhaar: 2541 3547 4759
Mr Sastry presented on 1 October 2024 and was discharged on 15/10/2024.
```

Every date of the patient moved by the same offset, in its original format, so the 14-day stay is
intact; "Sharma" became "Sastry" in both places; the new MR number still passes its Luhn check and
the new Aadhaar number its Verhoeff check; the age over 89 collapsed to `90+` as HIPAA Safe Harbor
requires. `--mode mask` prints `[NAME]`, `[DATE]` and so on instead, and `--mode hash` prints a
keyed hash per value. Surrogates are derived from `HMAC(REDACT_SECRET, patient key, value)`, so the
same patient gets the same surrogates in every note and nobody without the secret can reverse them.

## Why

De-identification systems are usually reported with token-level F1 alone. That hides the two numbers
a privacy review needs: how much PHI leaks through, and how much clinically useful text is destroyed.
`redact` measures both, per category, on a corpus where every span is known exactly and every test
name is unseen by the dictionaries and by training. It ships a strict mode whose extra over-redaction
is measured rather than asserted, and it covers identifiers that English-only toolkits ignore:
Aadhaar numbers, PIN codes, Indian phone and vehicle formats, medical council registration numbers.

## Architecture

```mermaid
flowchart LR
    T[note text] --> R[rules: regex + check digits + dictionaries]
    T --> C[CRF: token features, marginals]
    T -.optional.-> S[spaCy en_core_web_sm]
    T -.strict mode.-> K[allowlist catch-alls + span growth]
    R & C & S & K --> F[ensemble: noisy-OR fusion, per-category thresholds, overlap resolution]
    F --> U[surrogates: HMAC-seeded, format preserving, per-patient date shift]
    U --> A[API: batch + NDJSON streaming, audit chain, Prometheus, dashboard]
    G[seeded generator: 5 note types, 4 layouts, exact spans] --> C
    G --> B[benchmark: strict/relaxed P/R/F1, leakage, over-redaction, throughput]
```

Modules and data flow: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Methodology and metric
definitions: [docs/EVALUATION.md](docs/EVALUATION.md). Every number with the command that produced
it, and the known gaps: [REPORT.md](REPORT.md).

## Quickstart

```
git clone https://github.com/raunitgrey7/redact.git && cd redact
make setup     # uv sync, build the corpus, train the CRF, tune thresholds on dev
make test      # pytest
make bench     # held-out evaluation; writes benchmarks/results.json and RESULTS.md, refreshes this README
make serve     # API and dashboard at http://127.0.0.1:8000
```

`make lint` runs ruff, `make check` runs the benchmark with the CI quality gates in
`benchmarks/thresholds.json`, and `make docker-build` builds the image. Requirements: `uv` (it
installs Python 3.12; any Python 3.12 or newer works). spaCy and `en_core_web_sm` are installed as an optional extra and are off at
runtime unless `REDACT_USE_SPACY=1`; the benchmark measures them in their own rows.

## Using it

Command line:

```
uv run redact redact note.txt                       # surrogates to stdout
uv run redact redact note.txt --mode mask --strict  # tags instead of surrogates, strict mode
uv run redact detect note.txt                       # one JSON span per line
uv run redact generate --n 3                        # synthetic notes with gold spans
```

API (set `APP_API_KEY` to require an `X-API-Key` header, and `REDACT_SECRET` to a private value):

```
curl -s localhost:8000/v1/redact -H 'content-type: application/json' -d '{
  "notes": [{"id": "n1", "text": "Patient Name: Rajesh Sharma\nMRN: 48213390\nDOB: 12/03/1932", "patient_key": "48213390"}],
  "mode": "surrogate", "strict": false}'

printf '%s\n' '{"id":"a","text":"Phone: +91 98765 43210"}' '{"id":"b","text":"DOB 12/03/1932"}' \
  | curl -s -N 'localhost:8000/v1/redact/stream?mode=mask' --data-binary @-   # NDJSON in, NDJSON out
```

Other endpoints: `POST /v1/detect`, `GET /health`, `GET /metrics` (Prometheus text), `GET /v1/audit`,
`GET /v1/audit/verify` (recomputes the hash chain), `GET /v1/benchmark`, `GET /v1/info`, and the
dashboard at `/`. Every response carries an `X-Request-ID`, every request writes one JSON log line,
and every redaction request appends an audit entry with counts and hashes, never note text.

Python:

```python
from pathlib import Path
from redact.pipeline import Redactor

redactor = Redactor.load(Path("models"), secret="change-me")
result = redactor.redact("Mr Sharma, DOB 12/03/1932, MRN 48213390", strict=False)
print(result.text, result.counts())
```

## Measured results

Written by `make bench` from `benchmarks/results.json`; the block between the markers is replaced on
every run, so it always matches the JSON. Strict metrics need exact boundaries and category; relaxed
metrics accept any overlap of the same category; a gold span leaks if any of its non-whitespace
characters is left uncovered; over-redaction is the share of non-PHI tokens that were redacted.
`ensemble` (rules plus CRF) is the shipped default. Definitions: [docs/EVALUATION.md](docs/EVALUATION.md).

<!-- results:start -->
Test split: 478 notes, 160 patients, 9925 gold PHI spans, 598653 characters. Seed 42, 800 patients in total. Measured on macOS-26.5.1-arm64-arm-64bit-Mach-O (arm64), Python 3.13.17, 2026-10-25T03:57:37+00:00.

| System | Strict P | Strict R | Strict F1 | Relaxed F1 | Leaked spans | Leaked notes | Over-redaction |
|---|---|---|---|---|---|---|---|
| rules | 0.9563 | 0.9676 | 0.9619 | 0.9796 | 211/9925 (2.13%) | 120/478 (25.10%) | 0.78% |
| crf | 0.9986 | 0.8735 | 0.9318 | 0.9330 | 1251/9925 (12.60%) | 438/478 (91.63%) | 0.00% |
| spacy | 0.5368 | 0.3032 | 0.3875 | 0.4849 | 6298/9925 (63.46%) | 478/478 (100.00%) | 3.00% |
| ensemble | 0.9816 | 0.9912 | 0.9864 | 0.9909 | 74/9925 (0.75%) | 57/478 (11.92%) | 0.18% |
| ensemble+spacy | 0.9816 | 0.9910 | 0.9863 | 0.9908 | 76/9925 (0.77%) | 61/478 (12.76%) | 0.18% |
| ensemble_strict | 0.8240 | 0.9201 | 0.8694 | 0.9251 | 0/9925 (0.00%) | 0/478 (0.00%) | 3.80% |

Fresh corpus, seed 20261025, generated only for this measurement and never inspected during development (test split: 495 notes, 10120 gold spans):

| System | Strict P | Strict R | Strict F1 | Relaxed F1 | Leaked spans | Leaked notes | Over-redaction |
|---|---|---|---|---|---|---|---|
| ensemble | 0.9820 | 0.9907 | 0.9863 | 0.9909 | 81/10120 (0.80%) | 69/495 (13.94%) | 0.17% |
| ensemble_strict | 0.8197 | 0.9220 | 0.8678 | 0.9207 | 5/10120 (0.05%) | 5/495 (1.01%) | 3.97% |

Per category, ensemble (normal mode):

| Category | HIPAA | Gold | Strict P | Strict R | Strict F1 | Relaxed F1 | Leaked |
|---|---|---|---|---|---|---|---|
| NAME | 1 | 2785 | 0.9405 | 0.9759 | 0.9579 | 0.9702 | 61 |
| ADDRESS | 2 | 736 | 0.9945 | 0.9891 | 0.9918 | 0.9973 | 5 |
| DATE | 3 | 2871 | 0.9993 | 0.9986 | 0.9990 | 0.9995 | 2 |
| AGE | 3 | 130 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| PHONE | 4,5 | 862 | 0.9965 | 0.9988 | 0.9977 | 0.9988 | 1 |
| EMAIL | 6 | 430 | 0.9953 | 0.9953 | 0.9953 | 1.0000 | 2 |
| NATIONAL_ID | 7 | 221 | 1.0000 | 0.9910 | 0.9955 | 0.9955 | 0 |
| MRN | 8 | 441 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| HEALTH_PLAN | 9 | 282 | 1.0000 | 0.9965 | 0.9982 | 0.9982 | 1 |
| ACCOUNT | 10 | 138 | 1.0000 | 0.9928 | 0.9964 | 0.9964 | 1 |
| LICENSE | 11 | 418 | 0.9976 | 0.9976 | 0.9976 | 1.0000 | 1 |
| VEHICLE | 12 | 131 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| DEVICE | 13 | 280 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| URL | 14 | 142 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| IP | 15 | 58 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |

Per category, ensemble strict mode:

| Category | HIPAA | Gold | Strict P | Strict R | Strict F1 | Relaxed F1 | Leaked |
|---|---|---|---|---|---|---|---|
| NAME | 1 | 2785 | 0.7506 | 0.9781 | 0.8494 | 0.8650 | 0 |
| ADDRESS | 2 | 736 | 0.6704 | 0.7378 | 0.7025 | 0.8771 | 0 |
| DATE | 3 | 2871 | 0.9331 | 0.9474 | 0.9402 | 0.9886 | 0 |
| AGE | 3 | 130 | 0.9669 | 0.9000 | 0.9323 | 0.9641 | 0 |
| PHONE | 4,5 | 862 | 0.9931 | 0.9954 | 0.9942 | 0.9977 | 0 |
| EMAIL | 6 | 430 | 0.6860 | 0.6860 | 0.6860 | 1.0000 | 0 |
| NATIONAL_ID | 7 | 221 | 1.0000 | 0.9910 | 0.9955 | 0.9955 | 0 |
| MRN | 8 | 441 | 0.9932 | 0.9909 | 0.9921 | 0.9989 | 0 |
| HEALTH_PLAN | 9 | 282 | 0.9928 | 0.9823 | 0.9875 | 0.9947 | 0 |
| ACCOUNT | 10 | 138 | 1.0000 | 0.9928 | 0.9964 | 0.9964 | 0 |
| LICENSE | 11 | 418 | 0.9950 | 0.9522 | 0.9731 | 0.9780 | 0 |
| VEHICLE | 12 | 131 | 1.0000 | 0.9695 | 0.9845 | 0.9845 | 0 |
| DEVICE | 13 | 280 | 0.9842 | 0.6679 | 0.7957 | 0.8110 | 0 |
| URL | 14 | 142 | 0.2465 | 0.2465 | 0.2465 | 1.0000 | 0 |
| IP | 15 | 58 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| OTHER_ID | 18 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 |

Throughput (single process, median of 3 runs over the test split, 598653 characters):

| Stage | Seconds | Notes/s | Chars/s |
|---|---|---|---|
| rules_detect | 0.78 | 612.85 | 767542.9 |
| crf_detect | 1.507 | 317.11 | 397146.5 |
| ensemble_detect | 2.283 | 209.4 | 262257.2 |
| ensemble_redact_surrogate | 2.476 | 193.08 | 241811.9 |
| ensemble_strict_redact | 3.076 | 155.38 | 194602.0 |
| ensemble_with_spacy_detect | 11.477 | 41.65 | 52162.8 |

Surrogates (gold spans, test split): 2841/2871 dates shifted in their original format (98.96%), 30 masked as unparseable; intervals preserved 2204/2216 (99.46%); value-to-surrogate consistency 6529/6529 (100.00%) across 151 patients with several notes.
<!-- results:end -->

## Strict mode

Strict mode is for releases where a leak costs more than lost text. It lowers every acceptance
threshold to a floor of 0.2, adds the CRF's low-probability candidates, and runs allowlist
catch-alls: any digit run of five or more digits, any upper-case code with digits, any date-shaped or
OCR-damaged month fragment, any e-mail or URL shape, and any word of three or more letters (or any
capitalised word) that never occurred outside PHI in clean training notes. Overlapping candidates are
merged by union, and accepted spans grow over adjacent fragments OCR split off (initials, single
letters, identifier pieces). The `ensemble_strict` rows above show what that buys and what it costs.

The strict-mode rules were refined by inspecting leaks on the seed 42 test split, so its zero is an
optimistic figure. The fresh-corpus table, from a seed that was never inspected, is the honest
estimate for unseen notes.

## Limitations

- The corpus is synthetic. Template text has a closed vocabulary, so the CRF, and above all the
  strict-mode allowlist, look better here than on real notes with free text, typos and unseen
  formats. On real data the allowlist would redact far more ordinary words. These numbers measure
  this corpus; they are not a claim about i2b2 or any hospital's data.
- Error analysis used the seed 42 test split, which is why the fresh-seed corpus is reported.
- Conventions: hospital names are not PHI, every city mention is PHI, honorifics sit outside NAME
  spans. Other annotation guidelines differ and would change the scores.
- A numeric date's day and month order is inferred per note from its unambiguous dates, falling back
  to `REDACT_DAY_FIRST`. A note whose numeric dates are all ambiguous takes the fallback, which can be
  wrong; the benchmark reports how often inference matches the truth.
- spaCy's general-purpose NER adds no accuracy here and costs most of the throughput (see the
  `ensemble+spacy` rows), so it stays optional.
- No LLM is used anywhere; an LLM reviewer for low-confidence spans would be an optional add-on,
  never a dependency.
- Surrogate names come from the same name lists the generator uses. At hospital scale a larger pool
  is needed so surrogates are not reused across many patients.

## Roadmap

- Evaluate on a real public corpus (i2b2 2014) where licensing allows, with the same metrics.
- Note-level propagation: a name found once is redacted everywhere it recurs in the note.
- Optional LLM review of residual low-confidence spans behind a flag.
- Re-identification audit of surrogates (do they re-detect at the same rate as the originals).

## License

MIT.
