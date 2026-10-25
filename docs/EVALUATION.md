# Evaluation

All numbers in `README.md` and `REPORT.md` come from one command:

```
uv run python -m redact.bench
```

It builds (or loads from `data/`) the seeded corpus, trains the CRF if `models/` is missing, evaluates
every system on the held-out test split, measures throughput and surrogate behaviour, and writes
`benchmarks/results.json` and `benchmarks/RESULTS.md`. `--check` compares the results with the gates
in `benchmarks/thresholds.json`, which is what CI runs. `--runs N` sets the number of timing passes
(median reported), `--seed` and `--n-patients` change the corpus.

## Dataset

The corpus is synthetic with known ground truth. There is no public de-identification corpus that can
be redistributed with Indian identifiers, and real notes cannot be shipped in a repository, so the
generator is the dataset. Its design choices and why:

- **Patients and encounters.** 800 patients, 60 percent with Indian names, addresses (PIN codes),
  Aadhaar numbers and +91 phones, 40 percent with Western names, US addresses (ZIP codes), SSNs and US
  phones. Each patient has an admission note and, with probabilities 0.75, 0.55, 0.45 and 0.35, a
  discharge summary, radiology report, progress note and clinic letter. All notes of a patient share
  one encounter, so dates and identifiers are consistent across them.
- **Ages.** 20 percent of patients are over 89 so the AGE category has support; the rest follow a
  triangular distribution between 18 and 89 peaking at 72. Ages of relatives are always 89 or lower,
  so the corpus contains many ages that must not be redacted.
- **Identifiers follow real formats** including check digits: Aadhaar (Verhoeff), MR numbers (Luhn),
  NPI (Luhn with the 80840 prefix), GS1 UDI (mod-10), VIN (position 9) and DEA registration numbers.
  A valid check digit lets the rules separate an identifier from a random digit run.
- **Dates** are rendered in 17 styles (numeric with three separators and two year lengths, month
  names in full and abbreviated, ordinals, ISO, partial dates). Each note has a house style used 80
  percent of the time and an alternative style for the rest. Bare years are frequent and are not PHI.
- **Layouts.** Prose (35 percent), key-value headers (30 percent), upper-case legacy output (10
  percent) and OCR-like text (25 percent). The OCR layout applies per-character substitutions from the
  common confusion pairs (0/O, 1/l/I, 5/S, 8/B, 2/Z and letter pairs) at a rate of 1.5 percent,
  inserts spaces inside tokens at 0.4 percent, drops punctuation at 3 percent, flips case at 0.4
  percent and hard-wraps lines at 72 characters. Corruption is applied to PHI values as well.
- **Distractors.** Hospital names that contain person names (Henry Ford Hospital, Sir Ganga Ram
  Hospital), eponymous signs and diseases (Murphy's sign, Wells score, Parkinson's disease), drug
  names, vitals and lab values with slash and decimal patterns, ICD and CPT codes, bare years, and
  relatives' ages.
- **Held-out names.** Names are assigned to train, dev or test by a stable hash of the name
  (`redact.lexicon.split_of`). Test notes use only test-pool names, and the detector dictionaries and
  CRF training see only train-pool names. The benchmark therefore measures behaviour on names the
  system has never seen. Cities, streets, eponyms and drugs are shared across splits because a
  production gazetteer would cover them.

The corpus is cached under `data/` with a manifest holding the sha256 of the file, and the cache key
includes the generator version, the seed and the patient count. Counts per split, category, layout
and note type are in `benchmarks/results.json` under `meta.corpus`.

## Gold conventions

- Honorifics (Dr, Mr, Mrs) are not part of NAME spans. Clinician names are PHI, as are relatives'.
- Every city mention is ADDRESS, including the hospital's city. Hospital names themselves are not PHI.
- Any date more specific than a year is DATE (month plus year included). Bare years are not.
- Only ages over 89 are AGE.
- Phone and fax numbers share PHONE (HIPAA identifiers 4 and 5).
- `OTHER_ID` (HIPAA 18) is never gold; it is the category strict mode gives to digit runs and codes
  it cannot classify, so every `OTHER_ID` prediction counts as a false positive.

## Metrics

Let a prediction and a gold span be *exact* when start, end and category match, and *relaxed* when
they share the category and overlap by at least one character.

- **Strict precision, recall, F1** per category and micro-averaged over gold categories (OTHER_ID
  predictions count as false positives). Macro F1 averages over the categories present in the test
  split.
- **Relaxed precision, recall, F1** with overlap matching. A gold span found by two overlapping
  predictions counts once; a prediction overlapping no gold span of its category is a false positive.
- **Leakage (span rate)**: gold spans with at least one character not covered by any prediction of
  any category, divided by gold spans. **Leakage (note rate)**: notes with at least one leaked span.
  **Leakage (char rate)**: uncovered gold characters over gold characters. Category mistakes do not
  count as leakage because the text is still removed; they are reported separately as
  `category_confusions`.
- **Over-redaction**: tokens outside every gold span that fall inside a prediction, divided by all
  tokens outside gold spans. This is the price of strict mode.
- **Throughput**: wall-clock seconds for the whole test split in one process, median of the timing
  passes, reported as notes per second and characters per second for rules only, CRF only, the
  shipped ensemble (detect and detect plus surrogate replacement), strict mode, and the ensemble with
  spaCy when installed.
- **Surrogates**, measured on gold spans so detector errors do not blur them: share of dates shifted
  in their original style (the rest become `[DATE]`), share of consecutive date pairs whose interval is
  preserved after shifting, and value-to-surrogate consistency across all notes of one patient.

## Systems compared

`rules`, `crf` and `spacy` are single detectors; `ensemble` is rules plus CRF (the shipped default);
`ensemble+spacy` adds the spaCy detector; `ensemble_strict` is the shipped ensemble in strict mode.
Single-detector systems get their own per-category thresholds tuned on the dev split, so each system
is shown at its best operating point; the ensemble uses the thresholds saved by `make setup`.
Thresholds are chosen by one pass of coordinate ascent over a 0.20 to 0.95 grid maximising strict
micro-F1 on dev. The test split is never used for any tuning.

## Reproducing

```
make setup        # uv sync, corpus, CRF training, threshold tuning (about two to three minutes)
make bench        # evaluation, writes benchmarks/results.json and RESULTS.md, updates README.md
make check        # the CI quality gate against benchmarks/thresholds.json
```

Determinism: the corpus is a pure function of the seed; CRF training with L-BFGS on fixed data is
deterministic; thresholds are tuned deterministically. `tests/test_determinism.py` checks the corpus
hash, training and evaluation. Timing numbers vary with the machine and are reported with the platform
string in `results.json`.
