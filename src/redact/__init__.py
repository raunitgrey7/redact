"""redact: clinical text de-identification.

The package detects protected health information (PHI) in clinical notes with
three detectors (rules, a CRF sequence model and an optional spaCy model),
fuses them with per-category confidence, and replaces the spans with
format-preserving surrogates. Every number quoted in the documentation is
produced by ``python -m redact.bench``.
"""

__version__ = "0.1.0"
