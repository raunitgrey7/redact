"""Typed request and response models for the API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Mode = Literal["surrogate", "mask", "hash"]


class NoteIn(BaseModel):
    id: str | None = Field(default=None, max_length=128, description="Caller's note identifier, echoed back")
    text: str = Field(min_length=1, description="Clinical note text")
    patient_key: str | None = Field(
        default=None, max_length=128, description="Stable key for consistent surrogates and date shifts"
    )


class RedactRequest(BaseModel):
    notes: list[NoteIn] = Field(min_length=1)
    mode: Mode = "surrogate"
    strict: bool = False
    return_spans: bool = True


class DetectRequest(BaseModel):
    text: str = Field(min_length=1)
    strict: bool = False


class SpanOut(BaseModel):
    start: int
    end: int
    category: str
    confidence: float
    source: str


class ReplacementOut(BaseModel):
    start: int
    end: int
    category: str
    surrogate: str


class NoteResult(BaseModel):
    id: str | None
    text: str
    patient_key: str
    counts: dict[str, int]
    spans: list[SpanOut] | None = None
    replacements: list[ReplacementOut] | None = None


class RedactResponse(BaseModel):
    request_id: str
    mode: Mode
    strict: bool
    results: list[NoteResult]
    total_spans: int
    latency_ms: float


class DetectResponse(BaseModel):
    request_id: str
    strict: bool
    spans: list[SpanOut]
    counts: dict[str, int]


class HealthResponse(BaseModel):
    status: str
    version: str
    model_loaded: bool
    detectors: list[str]
    auth_required: bool


class AuditVerifyResponse(BaseModel):
    ok: bool
    entries: int
    first_bad_index: int | None
