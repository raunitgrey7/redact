"""Seeded synthetic corpus of clinical notes with exact PHI spans.

The generator builds each note from text segments, so every PHI value is
recorded with its exact character offsets even after OCR-style corruption and
hard line wrapping. See docs/EVALUATION.md for the statistical motivation of
each field distribution.
"""
