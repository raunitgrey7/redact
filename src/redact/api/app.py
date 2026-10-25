"""FastAPI application factory.

Endpoints: ``/health``, ``/metrics`` (Prometheus text), ``/v1/redact`` (batch),
``/v1/redact/stream`` (NDJSON in, NDJSON out), ``/v1/detect``, ``/v1/audit``,
``/v1/audit/verify``, ``/v1/benchmark``, ``/v1/info`` and the dashboard at ``/``.
Every request gets an ``X-Request-ID`` and a structured JSON log line; redaction
requests also append a hash-chained audit entry that never contains note text.
Handlers read their collaborators from ``app.state`` so the factory stays small
and tests can build several independent apps.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest
from pydantic import ValidationError
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from redact import __version__
from redact.api.schemas import (
    AuditVerifyResponse,
    DetectRequest,
    DetectResponse,
    HealthResponse,
    NoteIn,
    NoteResult,
    RedactRequest,
    RedactResponse,
    ReplacementOut,
    SpanOut,
)
from redact.audit import AuditLog
from redact.config import Settings
from redact.logsetup import configure_logging, request_id_var
from redact.pipeline import MODES, RedactionResult, Redactor

log = logging.getLogger("redact.api")
STATIC_DIR = Path(__file__).parent / "static"
router = APIRouter()


class Metrics:
    """Prometheus collectors on a private registry so tests can build several apps."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "redact_requests_total", "HTTP requests", ["endpoint", "status"], registry=self.registry
        )
        self.latency = Histogram(
            "redact_request_latency_seconds", "Request latency", ["endpoint"], registry=self.registry
        )
        self.spans = Counter("redact_spans_total", "PHI spans detected", ["category"], registry=self.registry)
        self.notes = Counter(
            "redact_notes_total", "Notes processed", ["mode", "strict"], registry=self.registry
        )
        self.chars = Counter("redact_chars_total", "Characters processed", registry=self.registry)


class RequestContextMiddleware:
    """Pure ASGI middleware: request id, latency, Prometheus counters and one JSON log line per request.

    It is deliberately not a ``BaseHTTPMiddleware``: that wrapper buffers and re-streams the request,
    which does not combine with an endpoint that reads the body while streaming its response.
    """

    def __init__(self, app: ASGIApp, metrics: Metrics) -> None:
        self.app = app
        self.metrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = Headers(scope=scope).get("x-request-id") or uuid.uuid4().hex
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        status = 500

        async def send_with_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message).append("X-Request-ID", request_id)
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            elapsed = time.perf_counter() - started
            path = scope["path"]
            self.metrics.requests.labels(endpoint=path, status=str(status)).inc()
            self.metrics.latency.labels(endpoint=path).observe(elapsed)
            fields = {
                "method": scope["method"],
                "path": path,
                "status": status,
                "latency_ms": round(elapsed * 1000, 2),
            }
            log.info("request", extra={"fields": fields})
            request_id_var.reset(token)


# Dependencies and helpers shared by the handlers.
def require_key(request: Request) -> None:
    expected = request.app.state.settings.api_key
    if not expected:
        return
    provided = request.headers.get("x-api-key", "")
    if not hmac.compare_digest(provided.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")


def validate_note(settings: Settings, note: NoteIn) -> None:
    if len(note.text) > settings.max_note_chars:
        raise HTTPException(status_code=413, detail=f"note longer than {settings.max_note_chars} characters")


def to_result(note: NoteIn, result: RedactionResult, return_spans: bool) -> NoteResult:
    return NoteResult(
        id=note.id,
        text=result.text,
        patient_key=result.patient_key,
        counts=result.counts(),
        spans=[SpanOut(**s.to_dict()) for s in result.spans] if return_spans else None,  # type: ignore[arg-type]
        replacements=[ReplacementOut(**r.to_dict()) for r in result.replacements] if return_spans else None,  # type: ignore[arg-type]
    )


def record_audit(
    request: Request,
    kind: str,
    results: list[RedactionResult],
    chars: int,
    mode: str,
    strict: bool,
    latency_ms: float,
) -> None:
    """Update counters and append an audit entry holding counts and hashes, never text."""
    metrics: Metrics = request.app.state.metrics
    settings: Settings = request.app.state.settings
    counts: dict[str, int] = {}
    for r in results:
        metrics.notes.labels(mode=mode, strict=str(strict).lower()).inc()
        for k, v in r.counts().items():
            counts[k] = counts.get(k, 0) + v
            metrics.spans.labels(category=k).inc(v)
    metrics.chars.inc(chars)
    key_id = (
        hashlib.sha256(request.headers.get("x-api-key", "").encode()).hexdigest()[:12]
        if settings.api_key
        else None
    )
    entry = {
        "request_id": request_id_var.get(),
        "kind": kind,
        "mode": mode,
        "strict": strict,
        "notes": len(results),
        "chars": chars,
        "spans": counts,
        "latency_ms": round(latency_ms, 2),
        "api_key_id": key_id,
        "input_sha256": hashlib.sha256("".join(r.patient_key for r in results).encode()).hexdigest()[:16],
    }
    request.app.state.audit.record(entry)


# Routes.
@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    red: Redactor = request.app.state.redactor
    auth = bool(request.app.state.settings.api_key)
    return HealthResponse(
        status="ok",
        version=__version__,
        model_loaded=red.crf is not None,
        detectors=red.detectors,
        auth_required=auth,
    )


@router.get("/metrics")
async def prometheus(request: Request) -> Response:
    return Response(generate_latest(request.app.state.metrics.registry), media_type=CONTENT_TYPE_LATEST)


@router.get("/v1/info", dependencies=[Depends(require_key)])
async def info(request: Request) -> dict[str, object]:
    return request.app.state.redactor.info()


@router.post("/v1/redact", response_model=RedactResponse, dependencies=[Depends(require_key)])
async def redact(body: RedactRequest, request: Request) -> RedactResponse:
    settings: Settings = request.app.state.settings
    if len(body.notes) > settings.max_batch:
        raise HTTPException(status_code=413, detail=f"batch larger than {settings.max_batch} notes")
    for note in body.notes:
        validate_note(settings, note)
    red: Redactor = request.app.state.redactor
    started = time.perf_counter()
    results = [
        await run_in_threadpool(red.redact, n.text, body.mode, body.strict, n.patient_key) for n in body.notes
    ]
    latency_ms = (time.perf_counter() - started) * 1000
    record_audit(
        request, "batch", results, sum(len(n.text) for n in body.notes), body.mode, body.strict, latency_ms
    )
    return RedactResponse(
        request_id=request_id_var.get(),
        mode=body.mode,
        strict=body.strict,
        results=[to_result(n, r, body.return_spans) for n, r in zip(body.notes, results, strict=True)],
        total_spans=sum(len(r.spans) for r in results),
        latency_ms=round(latency_ms, 2),
    )


@router.post("/v1/detect", response_model=DetectResponse, dependencies=[Depends(require_key)])
async def detect(body: DetectRequest, request: Request) -> DetectResponse:
    validate_note(request.app.state.settings, NoteIn(text=body.text))
    red: Redactor = request.app.state.redactor
    spans = await run_in_threadpool(red.detect, body.text, body.strict)
    counts: dict[str, int] = {}
    for s in spans:
        counts[str(s.category)] = counts.get(str(s.category), 0) + 1
    return DetectResponse(
        request_id=request_id_var.get(),
        strict=body.strict,
        spans=[SpanOut(**s.to_dict()) for s in spans],
        counts=dict(sorted(counts.items())),
    )  # type: ignore[arg-type]


@router.get("/v1/audit", dependencies=[Depends(require_key)])
async def audit_tail(request: Request, limit: int = Query(50, ge=1, le=1000)) -> list[dict[str, object]]:
    return request.app.state.audit.tail(limit)


@router.get("/v1/audit/verify", response_model=AuditVerifyResponse, dependencies=[Depends(require_key)])
async def audit_verify(request: Request) -> AuditVerifyResponse:
    return AuditVerifyResponse(**request.app.state.audit.verify())


@router.get("/v1/benchmark", dependencies=[Depends(require_key)])
async def benchmark(request: Request) -> JSONResponse:
    path: Path = request.app.state.settings.benchmark_results
    if not path.exists():
        raise HTTPException(status_code=404, detail="benchmarks/results.json not found; run make bench")
    return JSONResponse(json.loads(path.read_text(encoding="utf-8")))


@router.get("/", include_in_schema=False)
async def dashboard() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


class StreamEndpoint:
    """NDJSON in, NDJSON out, as a raw ASGI endpoint so request chunks are processed as they arrive.

    Starlette's ``StreamingResponse`` runs a disconnect listener that competes with the handler for
    ``receive()``; reading the request body from inside a streamed response therefore deadlocks.
    Handling the ASGI messages directly avoids that and keeps both directions streaming.
    """

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        request = Request(scope, receive)
        try:
            require_key(request)
            mode = request.query_params.get("mode", "surrogate")
            if mode not in MODES:
                raise HTTPException(status_code=422, detail=f"mode must be one of {MODES}")
        except HTTPException as exc:
            await JSONResponse({"detail": exc.detail}, status_code=exc.status_code)(scope, receive, send)
            return
        strict = request.query_params.get("strict", "false").lower() in {"1", "true", "yes"}
        return_spans = request.query_params.get("return_spans", "false").lower() in {"1", "true", "yes"}
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"application/x-ndjson")],
            }
        )
        collected: list[RedactionResult] = []
        chars: list[int] = []
        started = time.perf_counter()
        async for line in self._lines(receive):
            await send(
                {
                    "type": "http.response.body",
                    "body": await self._process(request, line, mode, strict, return_spans, collected, chars),
                    "more_body": True,
                }
            )
        record_audit(
            request, "stream", collected, sum(chars), mode, strict, (time.perf_counter() - started) * 1000
        )
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    @staticmethod
    async def _lines(receive: Receive) -> AsyncIterator[bytes]:
        """Yield complete non-empty lines as request chunks arrive."""
        buffer = b""
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            buffer += message.get("body", b"")
            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                if line.strip():
                    yield line
            if not message.get("more_body", False):
                break
        if buffer.strip():
            yield buffer

    @staticmethod
    async def _process(
        request: Request,
        raw: bytes,
        mode: str,
        strict: bool,
        return_spans: bool,
        collected: list[RedactionResult],
        chars: list[int],
    ) -> bytes:
        try:
            note = NoteIn.model_validate_json(raw)
            validate_note(request.app.state.settings, note)
        except (ValidationError, ValueError) as exc:
            return (json.dumps({"error": "invalid note", "detail": str(exc)[:200]}) + "\n").encode()
        except HTTPException as exc:
            return (json.dumps({"error": exc.detail}) + "\n").encode()
        result = await run_in_threadpool(
            request.app.state.redactor.redact, note.text, mode, strict, note.patient_key
        )
        collected.append(result)
        chars.append(len(note.text))
        return (to_result(note, result, return_spans).model_dump_json() + "\n").encode()


def create_app(settings: Settings | None = None, redactor: Redactor | None = None) -> FastAPI:
    """Build the application; ``redactor`` overrides loading from ``settings.model_dir`` (tests use this)."""
    settings = settings or Settings()
    configure_logging(settings.log_level)
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.redactor = redactor or Redactor.load(
            settings.model_dir, settings.secret, settings.use_spacy, settings.day_first
        )
        app.state.audit = AuditLog(settings.audit_log)
        log.info("redactor ready", extra={"fields": {"detectors": app.state.redactor.detectors}})
        yield

    app = FastAPI(
        title="redact", version=__version__, description="Clinical text de-identification", lifespan=lifespan
    )
    app.state.settings = settings
    app.state.metrics = metrics
    app.add_middleware(RequestContextMiddleware, metrics=metrics)
    app.include_router(router)
    app.add_route("/v1/redact/stream", StreamEndpoint(), methods=["POST"], include_in_schema=False)
    return app


app = create_app()
