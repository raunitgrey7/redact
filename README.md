# redact

Clinical text de-identification for Indian and Western hospital notes: a rules engine (regular
expressions, check digits, dictionaries), a CRF sequence model trained on a seeded synthetic corpus,
an optional spaCy detector, confidence-weighted fusion, format-preserving surrogates with per-patient
date shifting, a strict mode for maximal coverage, and a benchmark that reports span-level precision,
recall, leakage and over-redaction per HIPAA identifier category. Everything runs on a laptop CPU with
no API key and no network.

## What it does

Given a note such as an admission summary, `redact` finds the protected health information (names,
addresses, dates, ages over 89, phone numbers, emails, national ids, medical record numbers, health
plan and account numbers, licence numbers, vehicle and device identifiers, URLs, IPs) and rewrites
each value as a realistic surrogate of the same shape:

```
Patient Name: Rajesh Kumar Sharma        ->  Patient Name: Aishwarya Sita Chopra
MRN: MR482133907                         ->  MRN: MR746985654           (Luhn check digit still valid)
DOB: 12/03/1932   Age/Sex: 92/M          ->  DOB: 18/06/1932   Age/Sex: 90+/M
Phone: +91 98765 43210                   ->  Phone: +91 64411 77992
Aadhaar: 2363 0000 0000                  ->  Aadhaar: 2405 1443 3655    (Verhoeff check digit valid)
Mr Sharma presented on 5 March 2024      ->  Mr Chopra presented on 11 June 2024
```

Dates of one patient all move by the same signed offset (30 to 365 days), so intervals between
admission, imaging and follow-up are preserved, and the same name maps to the same surrogate in every
note of that patient, in any casing or "Last, First" form. Ages over 89 collapse to `90+` as the HIPAA
Safe Harbor method requires. Mask (`[NAME]`) and hash modes are available too.

## Why

De-identification systems are usually evaluated on token-level F1 alone. That hides the two numbers a
privacy officer actually needs: how much PHI leaks through, and how much clinically useful text is
destroyed. `redact` measures both, per category, on a corpus where every span is known exactly, with
names that the detectors have never seen, and it ships a strict mode whose extra over-redaction cost
is measured rather than asserted. It also covers identifiers that English-only toolkits ignore
(Aadhaar numbers, PIN codes, Indian phone and vehicle formats, medical council registration numbers).

## Architecture

```mermaid
flowchart LR
    T[note text] --> R[rules: regex + check digits + dictionaries]
    T --> C[CRF: token features, marginals]
    T -.optional.-> S[spaCy en_core_web_sm]
    T -.strict mode.-> K[catch-all rules + safe vocabulary]
    R & C & S & K --> F[ensemble: noisy-OR fusion, per-category thresholds, overlap resolution]
    F --> U[surrogates: HMAC-seeded, format preserving, per-patient date shift]
    U --> A[API: batch + NDJSON streaming, audit chain, Prometheus, dashboard]
    G[seeded corpus generator: 5 note types, 4 layouts, exact spans] --> C
    G --> B[benchmark: strict/relaxed P/R/F1, leakage, over-redaction, throughput]
```

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Methodology: [docs/EVALUATION.md](docs/EVALUATION.md).
Measured numbers with their commands: [REPORT.md](REPORT.md).

## Quickstart

```
cd ~/forge/redact
make setup     # uv sync, build the corpus, train the CRF, tune thresholds (about 90 seconds)
make test      # pytest
make bench     # evaluate on the held-out split, write benchmarks/results.json and RESULTS.md
make serve     # API and dashboard at http://127.0.0.1:8000
```

Requirements: `uv` and Python 3.13 (uv installs it). spaCy and `en_core_web_sm` are installed as an
optional extra and are off at runtime by default (`REDACT_USE_SPACY=1` enables them); the benchmark
measures them separately.

## Using it

Command line:

```
uv run redact redact note.txt                      # surrogate replacement to stdout
uv run redact redact note.txt --mode mask --strict  # tags instead of surrogates, strict mode
uv run redact detect note.txt                      # one JSON span per line
uv run redact generate --n 3                       # synthetic notes with gold spans
```

API (set `APP_API_KEY` to require an `X-API-Key` header):

```
curl -s localhost:8000/v1/redact -H 'content-type: application/json' -d '{
  "notes": [{"id": "n1", "text": "Patient Name: Rajesh Sharma\nMRN: 48213390\nDOB: 12/03/1932", "patient_key": "48213390"}],
  "mode": "surrogate", "strict": false}'

printf '%s\n' '{"id":"a","text":"Phone: +91 98765 43210"}' '{"id":"b","text":"DOB 12/03/1932"}' \
  | curl -s -N localhost:8000/v1/redact/stream?mode=mask --data-binary @-      # NDJSON in, NDJSON out
```

Other endpoints: `POST /v1/detect`, `GET /health`, `GET /metrics` (Prometheus text), `GET /v1/audit`,
`GET /v1/audit/verify` (hash chain check), `GET /v1/benchmark`, `GET /v1/info`, and the dashboard at `/`.
Every response carries an `X-Request-ID`; every redaction request appends an audit entry with counts
and hashes, never note text.

Python:

```python
from pathlib import Path
from redact.pipeline import Redactor

redactor = Redactor.load(Path("models"), secret="change-me")
result = redactor.redact("Mr Sharma, DOB 12/03/1932, MRN 48213390", strict=False)
print(result.text, result.counts())
```

## Measured results

The block below is written by `make bench` from `benchmarks/results.json`; the two always match.
Strict metrics require exact boundaries and category; relaxed metrics accept any overlap of the same
category; leakage counts gold spans with at least one uncovered character; over-redaction is the
share of non-PHI tokens that were redacted. All test names are unseen by the dictionaries and by
training. See [docs/EVALUATION.md](docs/EVALUATION.md) for definitions.

<!-- results:start -->
Run `make bench` to fill this section.
<!-- results:end -->

## Strict mode

Strict mode is for releases where a leak costs more than lost text: it lowers every acceptance
threshold to a floor, adds the CRF's low-probability candidates, runs catch-all rules (any digit run,
any upper-case code, any date-shaped fragment, any capitalised word absent from the training
vocabulary), takes the union of overlapping candidates and grows spans over adjacent fragments. The
benchmark table reports exactly what that buys and costs on the test split.

## Limitations

- The corpus is synthetic. Template-driven text has a closed vocabulary, so the CRF and especially
  the strict-mode vocabulary rule look better here than they would on real notes with free text,
  typos and unusual formats. Numbers are a measurement of this corpus, not a claim about i2b2 or
  real hospital data.
- Hospital names are treated as non-PHI and every city mention as PHI; other conventions exist.
- Numeric dates are ambiguous between day-first and month-first; the engine uses a configurable
  preference (`REDACT_DAY_FIRST`), so a US note processed with the Indian default may shift a date
  to a different but still consistent value.
- spaCy's general NER adds no accuracy on this corpus and costs most of the throughput; it is kept as
  an optional, measured detector.
- No LLM is used. An LLM reviewer behind a flag is on the roadmap, never a dependency.
- Surrogate names are drawn from the same name lists the generator uses; on real data a larger pool
  would be needed to avoid reusing surrogates across many patients.

## Roadmap

- Train and evaluate on a real public corpus (i2b2 2014) where licensing allows, with the same
  metrics.
- Document-level consistency across detectors (a name found once is found everywhere in the note).
- Optional LLM review of residual low-confidence spans behind a flag.
- Per-category audit of surrogate realism (do surrogates re-detect at the same rate as originals).

## License

MIT.
