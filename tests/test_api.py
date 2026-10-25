"""FastAPI service: health, metrics, auth, validation, batch, streaming, audit, dashboard."""

import json
from pathlib import Path

from fastapi.testclient import TestClient


def test_health_reports_model_and_detectors(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert (
        body["status"] == "ok"
        and body["model_loaded"] is True
        and "crf" in body["detectors"]
        and body["auth_required"] is False
    )


def test_request_id_is_echoed_or_generated(client: TestClient) -> None:
    assert client.get("/health", headers={"X-Request-ID": "abc-123"}).headers["X-Request-ID"] == "abc-123"
    generated = client.get("/health").headers["X-Request-ID"]
    assert len(generated) == 32


def test_metrics_are_prometheus_text(client: TestClient, sample_note: str) -> None:
    client.post("/v1/redact", json={"notes": [{"text": sample_note}]})
    r = client.get("/metrics")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    assert (
        "redact_requests_total" in r.text
        and 'redact_spans_total{category="NAME"}' in r.text
        and "redact_request_latency_seconds_bucket" in r.text
    )


def test_batch_redact_returns_spans_and_counts(client: TestClient, sample_note: str) -> None:
    r = client.post(
        "/v1/redact",
        json={
            "notes": [
                {"id": "a", "text": sample_note},
                {"id": "b", "text": "Phone: +91 98765 43210", "patient_key": "K"},
            ],
            "mode": "mask",
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "mask" and len(body["results"]) == 2 and body["total_spans"] > 10
    first, second = body["results"]
    assert first["id"] == "a" and "[NAME]" in first["text"] and first["counts"]["NAME"] >= 3
    assert second["patient_key"] == "K" and second["text"] == "Phone: [PHONE]"
    assert all({"start", "end", "category", "confidence", "source"} <= set(s) for s in first["spans"])


def test_return_spans_false_omits_spans(client: TestClient) -> None:
    r = client.post("/v1/redact", json={"notes": [{"text": "MRN: 48213390"}], "return_spans": False})
    assert r.status_code == 200 and r.json()["results"][0]["spans"] is None


def test_validation_errors(client: TestClient) -> None:
    assert client.post("/v1/redact", json={"notes": []}).status_code == 422
    assert client.post("/v1/redact", json={"notes": [{"text": ""}]}).status_code == 422
    assert client.post("/v1/redact", json={"notes": [{"text": "x"}], "mode": "shred"}).status_code == 422


def test_limits_return_413(app_factory) -> None:
    app, _ = app_factory(REDACT_MAX_NOTE_CHARS=20, REDACT_MAX_BATCH=1)
    with TestClient(app) as c:
        assert c.post("/v1/redact", json={"notes": [{"text": "x" * 21}]}).status_code == 413
        assert c.post("/v1/redact", json={"notes": [{"text": "x"}, {"text": "y"}]}).status_code == 413


def test_api_key_enforced_when_configured(app_factory) -> None:
    app, _ = app_factory(APP_API_KEY="s3cret")
    with TestClient(app) as c:
        assert c.get("/health").json()["auth_required"] is True
        assert c.post("/v1/redact", json={"notes": [{"text": "x"}]}).status_code == 401
        assert (
            c.post("/v1/redact", json={"notes": [{"text": "x"}]}, headers={"X-API-Key": "wrong"}).status_code
            == 401
        )
        ok = c.post(
            "/v1/redact", json={"notes": [{"text": "MRN: 48213390"}]}, headers={"X-API-Key": "s3cret"}
        )
        assert ok.status_code == 200
        audit = c.get("/v1/audit", headers={"X-API-Key": "s3cret"}).json()
        assert audit[-1]["api_key_id"] is not None and len(audit[-1]["api_key_id"]) == 12


def test_streaming_ndjson(client: TestClient, sample_note: str) -> None:
    lines = [
        json.dumps({"id": "1", "text": sample_note}),
        "not json",
        json.dumps({"id": "2", "text": "Email: a.b@x.org", "patient_key": "P"}),
        json.dumps({"text": ""}),
    ]
    with client.stream(
        "POST", "/v1/redact/stream?mode=mask&return_spans=true", content=("\n".join(lines) + "\n").encode()
    ) as r:
        assert r.status_code == 200 and r.headers["content-type"].startswith("application/x-ndjson")
        out = [json.loads(line) for line in r.iter_lines() if line]
    assert len(out) == 4
    assert out[0]["id"] == "1" and "[NAME]" in out[0]["text"] and out[0]["spans"]
    assert out[1]["error"] == "invalid note"
    assert out[2]["text"] == "Email: [EMAIL]" and out[2]["patient_key"] == "P"
    assert out[3]["error"] == "invalid note"
    assert client.get("/v1/audit").json()[-1]["kind"] == "stream"


def test_detect_endpoint(client: TestClient) -> None:
    r = client.post("/v1/detect", json={"text": "Phone: +91 98765 43210 on 12/03/2024", "strict": False})
    assert r.status_code == 200
    body = r.json()
    assert body["counts"] == {"DATE": 1, "PHONE": 1} and len(body["spans"]) == 2


def test_audit_trail_grows_and_verifies(client: TestClient, sample_note: str) -> None:
    before = len(client.get("/v1/audit").json())
    client.post("/v1/redact", json={"notes": [{"text": sample_note}], "strict": True})
    entries = client.get("/v1/audit").json()
    assert len(entries) == before + 1
    last = entries[-1]
    assert (
        last["kind"] == "batch" and last["strict"] is True and last["notes"] == 1 and "NAME" in last["spans"]
    )
    assert "Rajesh" not in json.dumps(last)
    assert client.get("/v1/audit/verify").json()["ok"] is True


def test_benchmark_endpoint(app_factory, tmp_path: Path) -> None:
    app, settings = app_factory()
    with TestClient(app) as c:
        assert c.get("/v1/benchmark").status_code == 404
        settings.benchmark_results.write_text(json.dumps({"meta": {"seed": 42}, "systems": {}}))
        assert c.get("/v1/benchmark").json()["meta"]["seed"] == 42


def test_dashboard_and_info(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"] and "redact" in r.text
    info = client.get("/v1/info").json()
    assert "thresholds" in info and "rules" in info["detectors"]
