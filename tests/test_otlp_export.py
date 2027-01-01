"""OTLP/HTTP export against a local collector, and OTLP/JSON file export."""

from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from typer.testing import CliRunner

import crashlab
from crashlab import otlp_export
from crashlab.cli import app
from crashlab.models import ErrorInfo, Run
from crashlab.store import Store
from tests.debug_fixtures import T0, chat, make_run, run_id, save, tool

runner = CliRunner()


@pytest.fixture(autouse=True)
def clean_otel_env(monkeypatch):
    import os

    for key in list(os.environ):
        if key.startswith("OTEL_"):
            monkeypatch.delenv(key, raising=False)


@pytest.fixture
def collector():
    state = {"requests": [], "responses": []}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            state["requests"].append(
                {
                    "method": "POST",
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": json.loads(body),
                }
            )
            code, response, extra = (
                state["responses"].pop(0) if state["responses"] else (200, {}, {})
            )
            data = json.dumps(response).encode() if response is not None else b""
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for key, value in extra.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    state["url"] = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _object(properties, required=()):
    return {
        "type": "object",
        "properties": properties,
        "required": list(required),
        "additionalProperties": False,
    }


VALUE = {
    "oneOf": [
        _object({"stringValue": {"type": "string"}}, ["stringValue"]),
        _object({"boolValue": {"type": "boolean"}}, ["boolValue"]),
        _object(
            {"intValue": {"type": "string", "pattern": "^-?[0-9]+$"}},
            ["intValue"],
        ),
        _object({"doubleValue": {"type": "number"}}, ["doubleValue"]),
        _object(
            {
                "arrayValue": _object(
                    {"values": {"type": "array", "items": {"$ref": "#/$defs/value"}}},
                    ["values"],
                )
            },
            ["arrayValue"],
        ),
    ]
}
ATTRS = {
    "type": "array",
    "items": _object(
        {"key": {"type": "string", "minLength": 1}, "value": {"$ref": "#/$defs/value"}},
        ["key", "value"],
    ),
}
NANO = {"type": "string", "pattern": "^[0-9]+$"}
SPAN_ID = {"type": "string", "pattern": "^[0-9a-f]{16}$"}
SCHEMA = {
    **_object(
        {
            "resourceSpans": {
                "type": "array",
                "minItems": 1,
                "items": _object(
                    {
                        "resource": _object({"attributes": ATTRS}, ["attributes"]),
                        "scopeSpans": {
                            "type": "array",
                            "items": _object(
                                {
                                    "scope": _object(
                                        {
                                            "name": {"type": "string"},
                                            "version": {"type": "string"},
                                        }
                                    ),
                                    "spans": {
                                        "type": "array",
                                        "items": _object(
                                            {
                                                "traceId": {
                                                    "type": "string",
                                                    "pattern": "^[0-9a-f]{32}$",
                                                },
                                                "spanId": SPAN_ID,
                                                "parentSpanId": SPAN_ID,
                                                "name": {"type": "string"},
                                                "kind": {
                                                    "type": "integer",
                                                    "enum": [1, 2, 3, 4, 5],
                                                },
                                                "flags": {"type": "integer"},
                                                "startTimeUnixNano": NANO,
                                                "endTimeUnixNano": NANO,
                                                "attributes": ATTRS,
                                                "events": {
                                                    "type": "array",
                                                    "items": _object(
                                                        {
                                                            "timeUnixNano": NANO,
                                                            "name": {"type": "string"},
                                                            "attributes": ATTRS,
                                                        },
                                                        ["timeUnixNano", "name"],
                                                    ),
                                                },
                                                "status": _object(
                                                    {
                                                        "code": {
                                                            "type": "integer",
                                                            "enum": [0, 1, 2],
                                                        },
                                                        "message": {"type": "string"},
                                                    },
                                                    ["code"],
                                                ),
                                            },
                                            [
                                                "traceId",
                                                "spanId",
                                                "name",
                                                "kind",
                                                "startTimeUnixNano",
                                                "endTimeUnixNano",
                                                "attributes",
                                                "status",
                                            ],
                                        ),
                                    },
                                },
                                ["scope", "spans"],
                            ),
                        },
                    },
                    ["resource", "scopeSpans"],
                ),
            }
        },
        ["resourceSpans"],
    ),
    "$defs": {"value": VALUE},
}


def _validate(value, schema):
    """Small validator for the schema subset above, used when jsonschema is not installed."""
    if "$ref" in schema:
        return _validate(value, SCHEMA["$defs"][schema["$ref"].split("/")[-1]])
    if "oneOf" in schema:
        matches = 0
        for option in schema["oneOf"]:
            try:
                _validate(value, option)
                matches += 1
            except AssertionError:
                pass
        assert matches == 1, (value, schema)
        return
    kind = schema.get("type")
    checks = {
        "object": lambda v: isinstance(v, dict),
        "array": lambda v: isinstance(v, list),
        "string": lambda v: isinstance(v, str),
        "boolean": lambda v: isinstance(v, bool),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    }
    if kind:
        assert checks[kind](value), (value, kind)
    if "enum" in schema:
        assert value in schema["enum"]
    if kind == "object":
        assert set(schema.get("required", [])) <= set(value), value
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            assert set(value) <= set(props), value
        for key, item in value.items():
            if key in props:
                _validate(item, props[key])
    if kind == "array":
        assert len(value) >= schema.get("minItems", 0)
        for item in value:
            _validate(item, schema["items"])
    if kind == "string":
        assert len(value) >= schema.get("minLength", 0)
        if "pattern" in schema:
            assert re.search(schema["pattern"], value), value


def check_payload(payload):
    try:
        import jsonschema
    except ImportError:
        _validate(payload, SCHEMA)
    else:
        jsonschema.Draft202012Validator.check_schema(SCHEMA)
        jsonschema.Draft202012Validator(SCHEMA).validate(payload)
    spans = _spans(payload)
    json.dumps(payload, allow_nan=False)
    ids = {s["spanId"] for s in spans}
    assert len(ids) == len(spans)
    assert len({s["traceId"] for s in spans}) == 1
    roots = [s for s in spans if "parentSpanId" not in s]
    assert len(roots) == 1
    for s in spans:
        assert int(s["traceId"], 16) != 0 and int(s["spanId"], 16) != 0
        if "parentSpanId" in s:
            assert s["parentSpanId"] in ids
        assert int(s["endTimeUnixNano"]) >= int(s["startTimeUnixNano"])
        keys = [a["key"] for a in s["attributes"]]
        assert len(keys) == len(set(keys))
    return spans


def _spans(payload):
    return payload["resourceSpans"][0]["scopeSpans"][0]["spans"]


def _attr(span):
    return {a["key"]: next(iter(a["value"].values())) for a in span["attributes"]}


def _ns(dt):
    delta = dt - datetime(1970, 1, 1, tzinfo=timezone.utc)
    return (delta.days * 86400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1000


@pytest.fixture
def recorded(crashlab_dir):
    store = Store()
    rid = run_id(1)
    c = chat(rid, 0, "private prompt", "private answer", tokens=(12, 0), at=T0)
    c.started_at = T0 + timedelta(microseconds=123456)
    c.request["params"] = {"temperature": 0.2, "max_tokens": 50}
    c.response["finish_reason"] = "tool_calls"
    t = tool(
        rid,
        1,
        "get_order",
        {"order_id": "A17"},
        error=ErrorInfo(type="ValueError", message="order missing"),
        at=T0 + timedelta(seconds=1),
        duration_ms=7.5,
    )
    make_run(
        store,
        1,
        status="error",
        error=ErrorInfo(type="ValueError", message="order missing"),
        steps=[c, t],
    )
    # make_run offsets the run start by its index; align it for exact timestamp assertions.
    run = store.load_run(rid)
    run.started_at = T0
    run.ended_at = T0 + timedelta(seconds=2)
    run.steps = [c, t]
    store.update_run(run)
    return run


def test_cli_posts_trace_with_headers(recorded, collector):
    save_steps = Store().load_run(recorded.run_id)
    assert len(save_steps.steps) == 2
    res = runner.invoke(
        app,
        [
            "export",
            recorded.run_id,
            "--otlp",
            "--endpoint",
            collector["url"],
            "--headers",
            "Authorization=Basic dGVzdDp0ZXN0==",
            "--headers",
            "x-team=demo,x-project=agents",
        ],
    )
    assert res.exit_code == 0, res.output
    assert len(collector["requests"]) == 1
    req = collector["requests"][0]
    assert req["path"] == "/v1/traces"
    assert req["headers"]["content-type"] == "application/json"
    assert req["headers"]["authorization"] == "Basic dGVzdDp0ZXN0=="
    assert req["headers"]["x-team"] == "demo"
    assert req["headers"]["x-project"] == "agents"
    spans = check_payload(req["body"])
    assert len(spans) == 3
    root, llm, failed = spans
    assert llm["parentSpanId"] == failed["parentSpanId"] == root["spanId"]
    assert _attr(root)["gen_ai.operation.name"] == "invoke_agent"
    a = _attr(llm)
    assert a["gen_ai.system"] == "openai"
    assert a["gen_ai.provider.name"] == "openai"
    assert a["gen_ai.operation.name"] == "chat"
    assert a["gen_ai.request.model"] == "gpt-4o-mini"
    assert a["gen_ai.usage.input_tokens"] == "12"
    assert a["gen_ai.usage.output_tokens"] == "0"
    assert a["gen_ai.request.temperature"] == 0.2
    assert llm["kind"] == 3
    assert llm["status"]["code"] == 1
    t = _attr(failed)
    assert t["gen_ai.operation.name"] == "execute_tool"
    assert t["gen_ai.tool.name"] == "get_order"
    assert json.loads(t["gen_ai.tool.call.arguments"]) == {"order_id": "A17"}
    assert t["error.type"] == "ValueError"
    assert failed["status"] == {"code": 2, "message": "order missing"}
    assert failed["events"][0]["name"] == "exception"
    assert root["status"]["code"] == 2
    assert int(root["startTimeUnixNano"]) == _ns(T0)
    assert int(root["endTimeUnixNano"]) == _ns(T0 + timedelta(seconds=2))
    assert int(llm["startTimeUnixNano"]) == _ns(T0 + timedelta(microseconds=123456))
    assert int(llm["endTimeUnixNano"]) - int(llm["startTimeUnixNano"]) == 120_000_000
    assert int(failed["endTimeUnixNano"]) - int(failed["startTimeUnixNano"]) == 7_500_000


def test_python_api_and_file_export_match(recorded, collector, tmp_path):
    result = crashlab.export_otlp(
        recorded,
        endpoint=collector["url"] + "/api/public/otel/v1/traces?tenant=1",
        headers={"x-test": "yes"},
        service_name="my-agent",
    )
    assert result["spans"] == 3
    req = collector["requests"][0]
    assert req["path"] == "/api/public/otel/v1/traces?tenant=1"
    assert req["headers"]["x-test"] == "yes"

    dest = tmp_path / "nested" / "trace.json"
    res = runner.invoke(
        app,
        [
            "export",
            recorded.run_id,
            "--format",
            "otlp-json",
            "-o",
            str(dest),
            "--service-name",
            "my-agent",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(dest.read_text())
    check_payload(payload)
    assert payload == req["body"]
    assert len(collector["requests"]) == 1

    other = tmp_path / "api.json"
    crashlab.export_otlp("last", path=other, service_name="my-agent")
    assert json.loads(other.read_text()) == payload
    assert otlp_export.write_otlp(recorded, other) == other

    imported = crashlab_import(dest)
    assert imported[0].name == recorded.name
    assert [s.operation for s in imported[0].steps] == ["chat", "execute_tool"]


def crashlab_import(path):
    from crashlab.ingest import from_otlp

    return from_otlp(path)


def test_truncation_redaction_and_content_modes(crashlab_dir):
    rid = run_id(2)
    c = chat(rid, 0, "private prompt", "private answer")
    t = tool(
        rid,
        1,
        "lookup",
        {"password": "hunter2-private", "text": "x" * 2000},
        "y" * 1500,
        at=T0,
    )
    c.span_id = "11" * 8
    t.span_id = "22" * 8
    run = Run(run_id=rid, name="agent", status="ok", started_at=T0, steps=[c, t])

    spans = check_payload(otlp_export.build_otlp(run, max_attr_length=80))
    attrs = _attr(spans[2])
    assert len(attrs["gen_ai.tool.call.arguments"]) == 80
    assert attrs["gen_ai.tool.call.arguments"].endswith("...")
    assert len(attrs["gen_ai.tool.call.result"]) == 80
    assert attrs["crashlab.content.truncated"] is True
    assert "hunter2-private" not in json.dumps(spans)
    assert "[REDACTED]" in attrs["gen_ai.tool.call.arguments"]
    assert "private prompt" not in json.dumps(spans)

    default = check_payload(otlp_export.build_otlp(run))
    assert len(_attr(default[2])["gen_ai.tool.call.arguments"]) == 1024

    all_content = json.dumps(check_payload(otlp_export.build_otlp(run, content="all")))
    assert "private prompt" in all_content and "private answer" in all_content

    none = check_payload(otlp_export.build_otlp(run, content="none"))
    assert "gen_ai.tool.call.arguments" not in _attr(none[2])
    assert "gen_ai.tool.call.result" not in _attr(none[2])
    assert _attr(none[2])["gen_ai.tool.name"] == "lookup"


def test_missing_usage_and_response_fallback(crashlab_dir):
    rid = run_id(3)
    c = chat(rid, 0, "hi", "hello")
    c.attributes = {}
    c.response = {"usage": {"prompt_tokens": 5}}
    run = Run(run_id=rid, name="agent", started_at=T0, steps=[c])
    spans = check_payload(otlp_export.build_otlp(run))
    attrs = _attr(spans[1])
    assert "gen_ai.system" not in attrs
    assert attrs["gen_ai.usage.input_tokens"] == "5"
    assert "gen_ai.usage.output_tokens" not in attrs
    assert attrs["gen_ai.operation.name"] == "chat"

    empty = Run(run_id="0" * 32, name="empty", started_at=T0)
    assert len(check_payload(otlp_export.build_otlp(empty))) == 1


def test_linked_children_are_one_trace(crashlab_dir):
    store = Store()
    parent = make_run(store, 1, name="parent")
    cid = run_id(2)
    child = Run(
        run_id=cid,
        name="child",
        status="ok",
        started_at=parent.started_at,
        env={"link": {"parent_run": parent.run_id, "trace": parent.run_id, "parent_step": 1}},
    )
    save(store, child, [chat(cid, 0, "hi", "hello", at=parent.started_at)])
    spans = check_payload(otlp_export.build_otlp(parent.run_id))
    assert len(spans) == 6
    child_root = next(s for s in spans if s["name"] == "child")
    parent_tool = next(
        s
        for s in spans
        if _attr(s)["crashlab.run_id"] == parent.run_id and _attr(s).get("crashlab.step") == "1"
    )
    assert child_root["parentSpanId"] == parent_tool["spanId"]
    assert len(check_payload(otlp_export.build_otlp(parent.run_id, include_children=False))) == 4
    assert len(check_payload(otlp_export.build_otlp(cid))) == 2


def test_environment_configuration(recorded, collector, monkeypatch):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", collector["url"])
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", collector["url"] + "/custom")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "x-a=one,x-b=two%20words")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_HEADERS", "X-A=three")
    monkeypatch.setenv("OTEL_SERVICE_NAME", "env-service")
    res = runner.invoke(app, ["export", "last", "--otlp"])
    assert res.exit_code == 0, res.output
    req = collector["requests"][0]
    assert req["path"] == "/custom"
    assert req["headers"]["x-a"] == "three"
    assert req["headers"]["x-b"] == "two words"
    resource = req["body"]["resourceSpans"][0]["resource"]
    assert _attr(resource)["service.name"] == "env-service"

    crashlab.export_otlp(recorded, headers={"x-a": "explicit"})
    assert collector["requests"][-1]["headers"]["x-a"] == "explicit"


def test_env_credentials_not_sent_to_another_collector(recorded, collector, monkeypatch):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "https://collector.example.invalid")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "x-collector-auth=private-value")
    crashlab.export_otlp(recorded, endpoint=collector["url"])
    assert "x-collector-auth" not in collector["requests"][0]["headers"]


@pytest.mark.parametrize("code", [429, 502, 503, 504])
def test_retries_transient_errors(recorded, collector, monkeypatch, code):
    monkeypatch.setattr(otlp_export.time, "sleep", lambda _: None)
    collector["responses"] = [(code, {}, {"Retry-After": "0"})]
    crashlab.export_otlp(recorded, collector["url"])
    assert len(collector["requests"]) == 2


@pytest.mark.parametrize("code", [400, 401, 403, 500])
def test_non_retryable_errors_fail_without_leaking_headers(recorded, collector, code):
    collector["responses"] = [(code, {"error": "private-header-value"}, {})]
    res = runner.invoke(
        app,
        [
            "export",
            recorded.run_id,
            "--otlp",
            "--endpoint",
            collector["url"],
            "--headers",
            "Authorization=private-header-value",
        ],
    )
    assert res.exit_code == 1
    assert f"HTTP {code}" in res.output
    assert "private-header-value" not in res.output
    assert len(collector["requests"]) == 1


def test_redirects_are_not_followed(recorded, collector):
    collector["responses"] = [(307, {}, {"Location": collector["url"] + "/elsewhere"})]
    with pytest.raises(crashlab.OTLPExportError, match="HTTP 307"):
        crashlab.export_otlp(recorded, collector["url"], headers={"x-key": "private"})
    assert len(collector["requests"]) == 1


def test_partial_success_and_empty_response(recorded, collector):
    collector["responses"] = [
        (200, {"partialSuccess": {"rejectedSpans": "1", "errorMessage": "bad span"}}, {}),
        (200, {"partialSuccess": {"errorMessage": "check attributes"}}, {}),
        (200, None, {}),
    ]
    with pytest.raises(crashlab.OTLPExportError, match="rejected 1"):
        crashlab.export_otlp(recorded, collector["url"])
    assert len(collector["requests"]) == 1
    with pytest.warns(RuntimeWarning, match="check attributes"):
        crashlab.export_otlp(recorded, collector["url"])
    assert crashlab.export_otlp(recorded, collector["url"])["spans"] == 3


def test_retry_exhaustion(recorded, collector, monkeypatch):
    monkeypatch.setattr(otlp_export.time, "sleep", lambda _: None)
    collector["responses"] = [(503, {}, {})] * 3
    with pytest.raises(crashlab.OTLPExportError, match="HTTP 503"):
        crashlab.export_otlp(recorded, collector["url"])
    assert len(collector["requests"]) == 3


@pytest.mark.parametrize(
    "endpoint",
    ["file:///tmp/trace", "ftp://example.com", "localhost:4318", "http://user:pass@localhost"],
)
def test_invalid_endpoints(recorded, endpoint):
    with pytest.raises(crashlab.OTLPExportError, match="OTLP endpoint"):
        crashlab.export_otlp(recorded, endpoint)


@pytest.mark.parametrize(
    "headers",
    [
        ["private-value"],
        {"X-Test": "private-value" + chr(13) + chr(10) + "Injected: yes"},
        {"Content-Type": "text/plain"},
        ["bad header=private-value"],
    ],
)
def test_invalid_headers(recorded, collector, headers):
    with pytest.raises(crashlab.OTLPExportError) as exc:
        crashlab.export_otlp(recorded, collector["url"], headers=headers)
    assert "private-value" not in str(exc.value)
    assert not collector["requests"]


@pytest.mark.parametrize(
    "args",
    [
        ["--otlp", "--format", "jsonl"],
        ["--otlp", "-o", "unused.json"],
        ["--endpoint", "http://localhost:4318"],
        ["--format", "otlp-json", "--headers", "x=y"],
        ["--content", "none"],
    ],
)
def test_conflicting_cli_options(recorded, args):
    res = runner.invoke(app, ["export", "last", *args])
    assert res.exit_code == 2, res.output


def test_missing_run_fails(crashlab_dir):
    res = runner.invoke(app, ["export", "missing", "--otlp"])
    assert res.exit_code == 1


def test_default_endpoint():
    assert otlp_export._endpoint(None) == "http://localhost:4318/v1/traces"
