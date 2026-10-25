# Stage 1: install dependencies and train the model so the image is self-contained.
FROM python:3.13-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /uvx /bin/
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --extra spacy --no-editable
RUN /app/.venv/bin/python -m redact.train --iterations 100

# Stage 2: runtime image, non-root, no build tools, no training data.
FROM python:3.13-slim
RUN useradd --create-home --uid 10001 redact
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/models /app/models
ENV PATH="/app/.venv/bin:$PATH" \
    REDACT_MODEL_DIR=/app/models \
    REDACT_AUDIT_LOG=/app/audit/audit.jsonl \
    PYTHONUNBUFFERED=1
RUN mkdir -p /app/audit && chown -R redact:redact /app
USER redact
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status == 200 else 1)"
CMD ["uvicorn", "redact.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
