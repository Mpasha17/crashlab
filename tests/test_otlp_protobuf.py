"""OTLP protobuf transport for collectors such as Arize Phoenix."""

from __future__ import annotations

import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from typer.testing import CliRunner

import crashlab
from crashlab._otlp_proto import encode
from crashlab.cli import app
from crashlab.models import ErrorInfo
from crashlab.otel import to_otlp
from crashlab.otlp_export import build_otlp
from crashlab.store import Store
from tests.debug_fixtures import chat, make_run, run_id


def decode(data):
    """Independent, minimal protobuf wire decoder: field number -> list of values."""
    pos = 0

    def varint():
        nonlocal pos
        value = 0
        shift = 0
        while True:
            byte = data[pos]
            pos += 1
            value |= (byte & 0x7F) << shift
            if byte < 128:
                return value
            shift += 7

    out = {}
    while pos < len(data):
        tag = varint()
        field, wire = tag >> 3, tag & 7
        if wire == 0:
            value = varint()
        else:
            size = varint() if wire == 2 else {1: 8, 5: 4}[wire]
            value = data[pos : pos + size]
            pos += size
        out.setdefault(field, []).append(value)
    return out


@pytest.fixture
def phoenix(monkeypatch):
    import os

    for key in list(os.environ):
        if key.startswith("OTEL_"):
            monkeypatch.delenv(key, raising=False)
    state = {"requests": [], "response": b""}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            content_type = self.headers.get("Content-Type")
            state["requests"].append(
                {
                    "type": content_type,
                    "body": body,
                    "path": self.path,
                    "auth": self.headers.get("x-test"),
                }
            )
            if content_type != "application/x-protobuf":
                self.send_response(415)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            data = state["response"]
            self.send_response(200)
            self.send_header("Content-Type", "application/x-protobuf")
            self.send_header("Content-Length", str(len(data)))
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


def test_falls_back_to_protobuf_and_encodes_trace(phoenix):
    rid = run_id(1)
    steps = [
        chat(rid, 0, "hi", error=ErrorInfo(type="RuntimeError", message="failed")),
    ]
    steps[0].request["params"] = {"temperature": 0.5}
    make_run(Store(), 1, steps=steps)
    res = CliRunner().invoke(
        app, ["export", rid, "--otlp", "--endpoint", phoenix["url"], "--headers", "x-test=yes"]
    )
    assert res.exit_code == 0, res.output
    assert [r["type"] for r in phoenix["requests"]] == [
        "application/json",
        "application/x-protobuf",
    ]
    sent = phoenix["requests"][-1]
    assert sent["path"] == "/v1/traces" and sent["auth"] == "yes"

    expected = build_otlp(rid)
    resource = decode(decode(sent["body"])[1][0])
    scope = decode(resource[2][0])
    assert decode(scope[1][0])[1][0] == b"crashlab"
    spans = [decode(x) for x in scope[2]]
    source = expected["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert len(spans) == len(source) == 2
    for actual, want in zip(spans, source, strict=True):
        assert actual[1][0].hex() == want["traceId"]
        assert actual[2][0].hex() == want["spanId"]
        assert actual[5][0].decode() == want["name"]
        assert struct.unpack("<Q", actual[7][0])[0] == int(want["startTimeUnixNano"])
        assert struct.unpack("<Q", actual[8][0])[0] == int(want["endTimeUnixNano"])
    assert spans[1][4][0] == spans[0][2][0]
    attrs = {}
    for raw in spans[1][9]:
        item = decode(raw)
        attrs[item[1][0].decode()] = decode(item[2][0])
    assert attrs["gen_ai.system"][1][0] == b"openai"
    assert attrs["gen_ai.usage.input_tokens"][3][0] == 100
    assert struct.unpack("<d", attrs["gen_ai.request.temperature"][4][0])[0] == 0.5
    assert decode(spans[1][15][0])[3][0] == 2
    assert decode(spans[1][11][0])[2][0] == b"exception"


def test_explicit_encoding_and_protobuf_partial_rejection(phoenix, monkeypatch):
    make_run(Store(), 1)
    with pytest.raises(crashlab.OTLPExportError, match="HTTP 415.*JSON"):
        crashlab.export_otlp("last", phoenix["url"], encoding="json")
    assert len(phoenix["requests"]) == 1

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
    result = crashlab.export_otlp("last", phoenix["url"])
    assert result["encoding"] == "protobuf"
    assert [r["type"] for r in phoenix["requests"]][1:] == ["application/x-protobuf"]

    # ExportTraceServiceResponse { partial_success { rejected_spans: 2, error_message: "bad" } }
    partial = bytes([8, 2, 18, 3]) + b"bad"
    phoenix["response"] = bytes([10, len(partial)]) + partial
    with pytest.raises(crashlab.OTLPExportError, match="rejected 2.*bad"):
        crashlab.export_otlp("last", phoenix["url"], encoding="protobuf")


def test_negative_integer_and_boolean_encoding():
    store = Store()
    make_run(store, 1)
    run = store.load_run("last")
    payload = to_otlp(run)
    payload["resourceSpans"][0]["resource"]["attributes"] = [
        {"key": "negative", "value": {"intValue": "-1"}},
        {"key": "flag", "value": {"boolValue": True}},
        {"key": "list", "value": {"arrayValue": {"values": [{"stringValue": "a"}]}}},
    ]
    encoded = decode(decode(decode(encode(payload))[1][0])[1][0])
    values = [decode(decode(x)[2][0]) for x in encoded[1]]
    assert values[0][3][0] == 2**64 - 1
    assert values[1][2][0] == 1
    assert decode(decode(values[2][5][0])[1][0])[1][0] == b"a"
