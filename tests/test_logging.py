"""Structured JSON logging."""

import json
import logging

from redact.logsetup import configure_logging, request_id_var


def test_log_lines_are_json_with_request_id_and_fields(capsys) -> None:
    configure_logging("INFO")
    token = request_id_var.set("req-123")
    try:
        logging.getLogger("redact.test").info("hello", extra={"fields": {"notes": 2}})
    finally:
        request_id_var.reset(token)
    line = capsys.readouterr().out.strip().splitlines()[-1]
    record = json.loads(line)
    assert record["msg"] == "hello" and record["request_id"] == "req-123" and record["notes"] == 2
    assert record["level"] == "INFO" and record["logger"] == "redact.test"


def test_uvicorn_loggers_are_routed_through_json(capsys) -> None:
    logging.getLogger("uvicorn.error").addHandler(logging.StreamHandler())
    configure_logging("INFO")
    logging.getLogger("uvicorn.error").info("Started server process")
    record = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert record["logger"] == "uvicorn.error" and record["msg"] == "Started server process"
    assert logging.getLogger("uvicorn.access").disabled
