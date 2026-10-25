# Architecture

`redact` turns a clinical note into a de-identified note in four stages. Every stage works on
character offsets into the original text, so nothing is ever re-tokenised or re-flowed between stages.

```
                 +-----------------+
   note text --> | detectors       |  rules (regex + check digits + dictionaries)
                 |                 |  CRF (linear-chain, token features, marginals)
                 |                 |  spaCy en_core_web_sm (optional, off by default)
                 |                 |  strict catch-alls (strict mode only)
                 +--------+--------+
                          | candidate spans (start, end, category, confidence, source)
                 +--------v--------+
                 | ensemble        |  cluster same-category overlaps, noisy-OR across detectors,
                 |                 |  per-category thresholds tuned on dev, overlap resolution
                 +--------+--------+
                          | accepted spans (non-overlapping)
                 +--------v--------+
                 | surrogates      |  format-preserving fakes, HMAC(secret, patient key, value),
                 |                 |  per-patient date shift, ages over 89 -> "90+"
                 +--------+--------+
                          | redacted text + replacements
                 +--------v--------+
                 | API / CLI       |  batch + NDJSON streaming, audit chain, metrics, dashboard
                 +-----------------+
```

## Modules

| Module | Responsibility |
|---|---|
| `redact.schema` | `Category`, `Span`, `Note`, the HIPAA identifier mapping. Spans are half-open character offsets. |
| `redact.text` | Offset-preserving tokenizer, word shapes, and the length-preserving OCR confusable normaliser. |
| `redact.checksums` | Verhoeff (Aadhaar), Luhn (MRN), NPI, GS1 (UDI), VIN and DEA check digits. |
| `redact.lexicon` | Name, city, street, eponym, drug and clinical word lists; stable 60/20/20 name split. |
| `redact.dates` | The 17 date styles, parsing with day-first preference, shifting in the original style. |
| `redact.corpus.*` | Synthetic corpus: identities (`people`, `identifiers`), sentence pools (`templates`), the segment builder that records exact spans through OCR noise and wrapping (`builder`, `noise`), note assembly (`generator`) and the cached dataset with manifest (`dataset`). |
| `redact.detectors.rules` | Regex, check digit and dictionary rules with calibrated per-rule confidences. |
| `redact.detectors.crf` | Feature extraction, BIO projection, training with name anonymisation, Viterbi spans and marginal candidates. |
| `redact.detectors.spacy_ner` | Optional spaCy wrapper mapping PERSON, GPE/LOC and digit-bearing DATE entities. |
| `redact.ensemble` | Candidate fusion, thresholds, overlap resolution, threshold tuning. |
| `redact.strict` | Safe vocabulary from clean training notes, allowlist catch-all rules, span snapping and growth over OCR fragments. |
| `redact.surrogate` | Deterministic format-preserving surrogates and date shifting. |
| `redact.pipeline` | `Redactor`: detect, fuse, replace; artefact loading with graceful degradation. |
| `redact.metrics` | Strict and relaxed P/R/F1, leakage, over-redaction, category confusion. |
| `redact.train` | Trains the CRF, builds the safe vocabulary, tunes thresholds, writes `models/`. |
| `redact.bench` | Evaluates every system on the test split and on a never-inspected fresh-seed corpus, measures throughput and surrogates, writes `benchmarks/`, enforces gates. |
| `redact.api.*` | FastAPI app, schemas, Prometheus metrics, request ids, auth, streaming, dashboard. |
| `redact.audit` | Hash-chained JSONL audit log. |
| `redact.cli` | `redact detect|redact|generate|train|bench|serve`. |

## Data flow in detail

1. **Generation.** `generate_corpus` draws patients and encounters with `random.Random(seed)`. Each
   patient yields one to five notes (admission, discharge, radiology, progress, letter) in one of four
   layouts (prose, key-value, upper-case, OCR). The `NoteBuilder` appends literal text and PHI values
   as separate segments; upper-casing, OCR corruption and hard wrapping are applied per segment, so a
   PHI span's offsets are exact by construction. Patients are split 60/20/20 and so are the name
   lists, which makes every test name unseen by the dictionaries and by CRF training.
2. **Detection.** Each detector returns `Span(start, end, category, confidence, source)`. Rules run
   digit patterns on the confusable-normalised copy of the text (same length, same offsets). The CRF
   tokenises, builds window features and returns Viterbi spans whose confidence is the mean marginal
   of the chosen tags; in strict mode it also returns runs of tokens whose PHI mass exceeds the floor.
3. **Fusion.** Overlapping same-category candidates form a cluster. The best confidence per detector
   family is combined with a noisy-OR, so agreement raises confidence and a single weak detector
   cannot. Boundaries come from the most confident candidate (normal) or the union (strict). Clusters
   below the per-category threshold are dropped; cross-category overlaps are resolved greedily by
   confidence. Strict mode keeps the uncovered remainder of a losing candidate and then grows spans
   over adjacent fragments (initials, OCR-split pieces, ordinal day fragments).
4. **Replacement.** `SurrogateEngine.replace` walks the accepted spans and substitutes a surrogate
   derived from `HMAC(secret, patient_key, category, value)`. Names map token by token through a
   per-patient table so "Rajesh Kumar Sharma", "Sharma" and "SHARMA, RAJESH" stay consistent. Dates
   are parsed in their style, shifted by the patient's signed offset (30 to 365 days) and rendered in
   the same style, so intervals survive. Identifiers keep letters and separators, redraw digits and
   get a fresh valid check digit. Unparseable dates fall back to `[DATE]`. Before shifting, the
   engine infers the note's numeric date convention from its unambiguous dates (a part above 12), so
   `03/05/2024` in a month-first note is shifted as 5 March; with no evidence it uses
   `REDACT_DAY_FIRST`.
5. **Serving.** The API loads the `Redactor` once per process. `/v1/redact` processes a batch;
   `/v1/redact/stream` reads NDJSON from the request body and writes one NDJSON result per note as
   soon as it is ready. Each request carries an `X-Request-ID`, emits one structured JSON log line
   and, for redaction requests, appends a hash-chained audit entry that holds counts and hashes but
   never note text.

## Configuration

Environment variables (see `redact.config.Settings`): `APP_API_KEY` (enables the `X-API-Key` check),
`REDACT_MODEL_DIR`, `REDACT_AUDIT_LOG`, `REDACT_SECRET` (surrogate HMAC key; set it in production),
`REDACT_MAX_NOTE_CHARS`, `REDACT_MAX_BATCH`, `REDACT_LOG_LEVEL`, `REDACT_USE_SPACY`,
`REDACT_DAY_FIRST` (numeric date order; India and most of the world are day-first, the US is not),
`REDACT_BENCHMARK_RESULTS`.

## Artefacts

`make setup` writes `data/corpus_<seed>_<patients>_<hash>.jsonl.gz` with a manifest (sha256, counts)
and `models/crf.pkl`, `models/vocab.json`, `models/ensemble.json`, `models/train_info.json`. The
model directory is what the API, the CLI and the benchmark load; a missing model degrades the service
to rules-only and `/health` reports `model_loaded: false`.
