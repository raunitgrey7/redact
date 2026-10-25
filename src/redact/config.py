"""Runtime settings read from environment variables (no config files, no secrets in code)."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All knobs the API needs. ``APP_API_KEY`` unset means the API is open (local use only)."""

    api_key: str | None = Field(default=None, alias="APP_API_KEY")
    model_dir: Path = Field(default=Path("models"), alias="REDACT_MODEL_DIR")
    audit_log: Path = Field(default=Path("audit/audit.jsonl"), alias="REDACT_AUDIT_LOG")
    secret: str = Field(default="redact-dev-secret-change-me", alias="REDACT_SECRET")
    max_note_chars: int = Field(default=100_000, alias="REDACT_MAX_NOTE_CHARS")
    max_batch: int = Field(default=64, alias="REDACT_MAX_BATCH")
    log_level: str = Field(default="INFO", alias="REDACT_LOG_LEVEL")
    use_spacy: bool = Field(default=False, alias="REDACT_USE_SPACY")
    day_first: bool = Field(default=True, alias="REDACT_DAY_FIRST")
    benchmark_results: Path = Field(default=Path("benchmarks/results.json"), alias="REDACT_BENCHMARK_RESULTS")

    model_config = SettingsConfigDict(populate_by_name=True, extra="ignore")
