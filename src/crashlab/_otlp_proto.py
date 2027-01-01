"""Minimal OTLP protobuf encoder for collectors that do not accept JSON, such as Arize Phoenix."""

from __future__ import annotations

import struct
from typing import Any


def _varint(n: int) -> bytes:
    n &= (1 << 64) - 1
    out = bytearray()
    while n > 127:
        out.append((n & 127) | 128)
        n >>= 7
    out.append(n)
    return bytes(out)


def _bytes(field: int, value: bytes) -> bytes:
    return _varint((field << 3) | 2) + _varint(len(value)) + value


def _str(field: int, value: str) -> bytes:
    return _bytes(field, value.encode("utf-8"))


def _int(field: int, value: int) -> bytes:
    return _varint(field << 3) + _varint(int(value))


def _fixed64(field: int, value: int) -> bytes:
    return _varint((field << 3) | 1) + struct.pack("<Q", int(value))


def _value(v: dict[str, Any]) -> bytes:
    if "stringValue" in v:
        return _str(1, v["stringValue"])
    if "boolValue" in v:
        return _int(2, int(v["boolValue"]))
    if "intValue" in v:
        return _int(3, int(v["intValue"]))
    if "doubleValue" in v:
        return _varint((4 << 3) | 1) + struct.pack("<d", float(v["doubleValue"]))
    if "arrayValue" in v:
        return _bytes(5, b"".join(_bytes(1, _value(x)) for x in v["arrayValue"].get("values", [])))
    raise ValueError("unsupported OTLP attribute value")


def _attrs(field: int, attrs: list[dict[str, Any]]) -> bytes:
    return b"".join(_bytes(field, _str(1, a["key"]) + _bytes(2, _value(a["value"]))) for a in attrs)


def _span(s: dict[str, Any]) -> bytes:
    out = [
        _bytes(1, bytes.fromhex(s["traceId"])),
        _bytes(2, bytes.fromhex(s["spanId"])),
        _str(5, s["name"]),
        _int(6, s["kind"]),
        _fixed64(7, int(s["startTimeUnixNano"])),
        _fixed64(8, int(s["endTimeUnixNano"])),
        _attrs(9, s.get("attributes", [])),
    ]
    if s.get("parentSpanId"):
        out.append(_bytes(4, bytes.fromhex(s["parentSpanId"])))
    if "flags" in s:
        out.append(_varint((16 << 3) | 5) + struct.pack("<I", int(s["flags"])))
    for e in s.get("events", []):
        event = (
            _fixed64(1, int(e["timeUnixNano"]))
            + _str(2, e["name"])
            + _attrs(3, e.get("attributes", []))
        )
        out.append(_bytes(11, event))
    status = s.get("status", {})
    encoded_status = b""
    if "message" in status:
        encoded_status += _str(2, status["message"])
    encoded_status += _int(3, status.get("code", 0))
    out.append(_bytes(15, encoded_status))
    return b"".join(out)


def encode(payload: dict[str, Any]) -> bytes:
    """Encode an OTLP/JSON export request as binary OTLP protobuf."""
    out = []
    for rs in payload["resourceSpans"]:
        resource = _attrs(1, rs["resource"].get("attributes", []))
        scopes = []
        for ss in rs["scopeSpans"]:
            scope = ss.get("scope", {})
            encoded_scope = b""
            if "name" in scope:
                encoded_scope += _str(1, scope["name"])
            if "version" in scope:
                encoded_scope += _str(2, scope["version"])
            scopes.append(
                _bytes(
                    2,
                    _bytes(1, encoded_scope) + b"".join(_bytes(2, _span(s)) for s in ss["spans"]),
                )
            )
        out.append(_bytes(1, _bytes(1, resource) + b"".join(scopes)))
    return b"".join(out)


def _fields(data: bytes) -> list[tuple[int, int, Any]]:
    pos = 0

    def read_varint() -> int:
        nonlocal pos
        result = 0
        shift = 0
        while pos < len(data) and shift < 70:
            b = data[pos]
            pos += 1
            result |= (b & 127) << shift
            if not b & 128:
                return result
            shift += 7
        raise ValueError("invalid protobuf varint")

    fields: list[tuple[int, int, Any]] = []
    while pos < len(data):
        tag = read_varint()
        field, wire = tag >> 3, tag & 7
        if wire == 0:
            fields.append((field, wire, read_varint()))
            continue
        if wire == 2:
            size = read_varint()
        elif wire == 1:
            size = 8
        elif wire == 5:
            size = 4
        else:
            raise ValueError("invalid protobuf wire type")
        if pos + size > len(data):
            raise ValueError("truncated protobuf message")
        fields.append((field, wire, data[pos : pos + size]))
        pos += size
    return fields


def decode_response(data: bytes) -> dict[str, Any]:
    """Decode ExportTraceServiceResponse into the equivalent JSON structure."""
    result: dict[str, Any] = {}
    for field, wire, value in _fields(data):
        if field == 1 and wire == 2:
            partial: dict[str, Any] = {}
            for f, w, v in _fields(value):
                if f == 1 and w == 0:
                    partial["rejectedSpans"] = v if v < 2**63 else v - 2**64
                elif f == 2 and w == 2:
                    partial["errorMessage"] = v.decode("utf-8", errors="replace")
            result["partialSuccess"] = partial
    return result
