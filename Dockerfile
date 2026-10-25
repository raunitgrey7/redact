# Stage 1: install the locked dependencies and train the model, so the image is self-contained.
FROM python:3.13-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /uvx /bin/
ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
# spaCy is an optional detector that the benchmark shows adds no accuracy, so the image leaves it out.
RUN uv sync --frozen --no-dev --no-editable
RUN /app/.venv/bin/python -m redact.train

# Stage 2: runtime image. Non-root, no build tools, no training corpus; code and model are read-only.
FROM python:3.13-slim
RUN useradd --create-home --uid 10001 redact
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/models /app/models
COPY benchmarks/results.json /app/benchmarks/results.json
ENV PATH="/app/.venv/bin:$PATH" \
    REDACT_MODEL_DIR=/app/models \
    REDACT_AUDIT_LOG=/app/audit/audit.jsonl \
    REDACT_BENCHMARK_RESULTS=/app/benchmarks/results.json \
    PYTHONUNBUFFERED=1
RUN mkdir -p /app/audit && chown redact:redact /app/audit
USER redact
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import sys, urllib.request; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status != 200)"
CMD ["uvicorn", "redact.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
