"""Send recorded runs as OpenTelemetry traces over OTLP/HTTP JSON, without extra dependencies."""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
import random
import re
import time
import warnings
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from . import _otlp_proto, otel
from ._version import __version__
from .models import Run, Step
from .store import Store
from .store.redact import redact

__all__ = ["OTLPExportError", "build_otlp", "export_otlp", "write_otlp"]

DEFAULT_ENDPOINT = "http://localhost:4318"
DEFAULT_MAX_ATTR_LENGTH = 1024
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_RETRY_STATUS = {408, 429, 502, 503, 504}
_MAX_REQUEST = 64 * 1024 * 1024
_MAX_RESPONSE = 4 * 1024 * 1024
_HEADER_NAME = re.compile(r"^[!#$%&'*+.^_\x60|~0-9A-Za-z-]+$")
_CONTENT = ("tools", "all", "none")

Headers = Mapping[str, str] | Sequence[str] | str


class _UnsupportedJSON(RuntimeError):
    pass


class OTLPExportError(RuntimeError):
    """The trace could not be built, written or delivered."""


def _ns(ts: datetime) -> int:
    ts = ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts.astimezone(timezone.utc)
    delta = ts - _EPOCH
    micros = (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds
    return max(0, micros * 1000)


def _step_window(run: Run, step: Step) -> tuple[int, int]:
    start = _ns(step.started_at or run.started_at)
    duration = step.duration_ms
    extra = round(duration * 1_000_000) if math.isfinite(duration) and duration > 0 else 0
    return start, start + extra


def _plain(value: Any, depth: int = 0) -> Any:
    if depth > 40:
        return "..."
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Mapping):
        return {str(k): _plain(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v, depth + 1) for v in value]
    return str(value)


def _truncate(text: str, limit: int) -> str:
    text = text.encode("utf-8", "backslashreplace").decode("utf-8")
    if len(text) <= limit:
        return text
    if limit <= 3:
        return text[:limit]
    return text[: limit - 3] + "..."


def _content(value: Any) -> str:
    if isinstance(value, str):
        return str(redact(value))
    return json.dumps(redact(_plain(value)), ensure_ascii=False, default=str, separators=(",", ":"))


def _set(obj: dict[str, Any], key: str, value: Any) -> None:
    attrs = obj.setdefault("attributes", [])
    attrs[:] = [a for a in attrs if a["key"] != key]
    encoded: dict[str, Any]
    if isinstance(value, bool):
        encoded = {"boolValue": value}
    elif isinstance(value, int):
        encoded = (
            {"intValue": str(value)} if -(2**63) <= value < 2**63 else {"stringValue": str(value)}
        )
    elif isinstance(value, float):
        if not math.isfinite(value):
            return
        encoded = {"doubleValue": value}
    elif isinstance(value, (list, tuple)):
        encoded = {"arrayValue": {"values": [{"stringValue": str(v)} for v in value]}}
    else:
        encoded = {"stringValue": str(value)}
    attrs.append({"key": key, "value": encoded})


def _drop(span: dict[str, Any], *keys: str) -> None:
    span["attributes"] = [a for a in span.get("attributes", []) if a["key"] not in keys]


def _token(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        if isinstance(value, float) and (not math.isfinite(value) or not value.is_integer()):
            return None
        n = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return n if 0 <= n < 2**63 else None


def _clean_attrs(attrs: list[dict[str, Any]], limit: int) -> bool:
    truncated = False

    def clean(val: dict[str, Any]) -> None:
        nonlocal truncated
        text = str(redact(val["stringValue"]))
        truncated |= len(text) > limit
        val["stringValue"] = _truncate(text, limit)

    kept: list[dict[str, Any]] = []
    for attr in attrs:
        val = attr["value"]
        if "stringValue" in val:
            clean(val)
        elif "arrayValue" in val:
            for item in val["arrayValue"].get("values", []):
                if "stringValue" in item:
                    clean(item)
        elif ("doubleValue" in val and not math.isfinite(val["doubleValue"])) or (
            "intValue" in val and not -(2**63) <= int(val["intValue"]) < 2**63
        ):
            continue
        kept.append(attr)
    attrs[:] = kept
    return truncated


def _resolve(run: Run | str, store: Store | None) -> tuple[Run, Store | None]:
    if isinstance(run, Run):
        return run, store
    if isinstance(run, str):
        store = store if store is not None else Store()
        return store.load_run(run), store
    raise TypeError("run must be a crashlab Run or a run id")


def _validate_url(url: str) -> str:
    try:
        if (
            not isinstance(url, str)
            or not url
            or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url)
        ):
            raise ValueError
        parts = urlsplit(url)
        _ = parts.port
        if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
            raise ValueError
        if parts.username is not None or parts.password is not None or parts.fragment:
            raise ValueError
    except ValueError:
        raise OTLPExportError(
            "OTLP endpoint must be an http:// or https:// URL without credentials or a fragment; "
            "pass authentication with headers"
        ) from None
    return url


def _with_traces_path(url: str) -> str:
    _validate_url(url)
    parts = urlsplit(url)
    path = parts.path.rstrip("/")
    if not path.endswith("/v1/traces"):
        path += "/v1/traces"
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, ""))


def _endpoint(endpoint: str | None) -> str:
    if endpoint is not None:
        return _with_traces_path(endpoint)
    specific = os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "").strip()
    if specific:
        return _validate_url(specific)
    base = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip() or DEFAULT_ENDPOINT
    return _with_traces_path(base)


def _display_url(url: str) -> str:
    parts = urlsplit(url)
    return str(redact(urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))))


def _origin(url: str) -> tuple[str, str | None, int | None]:
    p = urlsplit(url)
    scheme = p.scheme.lower()
    return scheme, p.hostname, p.port or (443 if scheme == "https" else 80)


def _header_pair(raw: str) -> tuple[str, str]:
    if "=" not in raw:
        raise OTLPExportError("invalid OTLP header: expected key=value")
    key, value = raw.split("=", 1)
    return key.strip(), value.strip()


def _split_headers(raw: str) -> list[str]:
    parts = raw.split(",")
    for part in parts:
        key, sep, _ = part.partition("=")
        if not sep or not _HEADER_NAME.fullmatch(key.strip()):
            return [raw]
    return parts


def _parse_headers(headers: Headers | None, *, env: bool = False) -> dict[str, str]:
    out: dict[str, str] = {}

    def add(key: Any, value: Any) -> None:
        if not isinstance(key, str) or not isinstance(value, str):
            raise OTLPExportError("OTLP header names and values must be strings")
        key, value = key.strip(), value.strip()
        if not _HEADER_NAME.fullmatch(key):
            raise OTLPExportError("invalid OTLP header name")
        if any(ord(c) < 32 or ord(c) == 127 for c in value):
            raise OTLPExportError(f"invalid control character in OTLP header {key!r}")
        try:
            value.encode("latin-1")
        except UnicodeEncodeError:
            raise OTLPExportError(f"OTLP header {key!r} contains unsupported characters") from None
        lower = key.lower()
        if lower in (
            "content-type",
            "content-length",
            "content-encoding",
            "host",
            "transfer-encoding",
        ):
            raise OTLPExportError(f"OTLP header {key!r} is managed by crashlab")
        for existing in list(out):
            if existing.lower() == lower:
                del out[existing]
        out[key] = value

    if headers is None:
        return out
    if isinstance(headers, Mapping):
        for key, value in headers.items():
            add(key, value)
        return out
    items = [headers] if isinstance(headers, str) else list(headers)
    for item in items:
        if not isinstance(item, str):
            raise OTLPExportError("invalid OTLP header: expected key=value")
        if env:
            for part in item.split(","):
                if part.strip():
                    key, value = _header_pair(part)
                    add(unquote(key), unquote(value))
        else:
            for part in _split_headers(item):
                key, value = _header_pair(part)
                add(key, value)
    return out


def _merge_headers(*groups: dict[str, str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for group in groups:
        for key, value in group.items():
            for existing in list(out):
                if existing.lower() == key.lower():
                    del out[existing]
            out[key] = value
    return out


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> None:
        # Never forward authentication headers to another location.
        return None


def _retry_delay(attempt: int, retry_after: str | None) -> float:
    if retry_after:
        try:
            seconds = float(retry_after)
            if math.isfinite(seconds):
                return max(0.0, seconds)
        except ValueError:
            try:
                when = parsedate_to_datetime(retry_after)
                if when.tzinfo is None:
                    when = when.replace(tzinfo=timezone.utc)
                return max(0.0, (when - datetime.now(timezone.utc)) / timedelta(seconds=1))
            except (TypeError, ValueError, OverflowError):
                pass
    return float(min(8.0, 0.5 * (2**attempt)) * random.uniform(0.8, 1.2))


def _send(
    body: bytes,
    url: str,
    headers: dict[str, str],
    timeout: float,
    retries: int,
    *,
    protobuf: bool = False,
    fallback: bool = False,
) -> dict[str, Any]:
    content_type = "application/x-protobuf" if protobuf else "application/json"
    request_headers = _merge_headers(
        {
            "Accept": content_type,
            "User-Agent": f"crashlab/{__version__}",
        },
        headers,
        {"Content-Type": content_type},
    )
    host = (urlsplit(url).hostname or "").lower()
    if host in ("localhost", "127.0.0.1", "::1"):
        opener = build_opener(_NoRedirect(), ProxyHandler({}))
    else:
        opener = build_opener(_NoRedirect())
    shown = _display_url(url)
    response_body = b""
    for attempt in range(retries + 1):
        retry_after = None
        try:
            req = Request(url, data=body, headers=request_headers, method="POST")
            with opener.open(req, timeout=timeout) as response:
                response_body = response.read(_MAX_RESPONSE + 1)
            if len(response_body) > _MAX_RESPONSE:
                raise OTLPExportError(f"OTLP response from {shown} exceeds 4 MiB")
            break
        except HTTPError as exc:
            code = exc.code
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            exc.close()
            if code == 415 and fallback:
                raise _UnsupportedJSON() from None
            if code not in _RETRY_STATUS or attempt >= retries:
                hint = ""
                if 300 <= code < 400:
                    hint = " (redirects are not followed; use the final endpoint)"
                elif code == 415:
                    hint = (
                        " (the collector did not accept "
                        + ("OTLP/HTTP protobuf" if protobuf else "OTLP/HTTP JSON")
                        + ")"
                    )
                raise OTLPExportError(
                    f"OTLP export to {shown} failed with HTTP {code}{hint}"
                ) from None
        except (URLError, OSError, http.client.HTTPException) as exc:
            if attempt >= retries:
                reason = exc.reason if isinstance(exc, URLError) else exc
                detail = str(redact(str(reason)))
                for value in headers.values():
                    if value:
                        detail = detail.replace(value, "[REDACTED]")
                raise OTLPExportError(f"OTLP export to {shown} failed: {detail}") from None
        except ValueError:
            raise OTLPExportError(f"invalid OTLP request to {shown}") from None
        delay = _retry_delay(attempt, retry_after)
        if delay > 30:
            raise OTLPExportError(
                f"OTLP export to {shown} failed; collector asked to retry after {delay:.0f} seconds"
            )
        time.sleep(delay)

    rejected = 0
    warning = ""
    if response_body.strip():
        decoded: Any
        try:
            decoded = (
                _otlp_proto.decode_response(response_body)
                if protobuf
                else json.loads(response_body)
            )
        except (ValueError, UnicodeDecodeError):
            decoded = None
        if isinstance(decoded, dict):
            partial = decoded.get("partialSuccess") or decoded.get("partial_success")
            if isinstance(partial, dict):
                raw = partial.get("rejectedSpans", partial.get("rejected_spans", 0)) or 0
                try:
                    rejected = int(raw)
                except (TypeError, ValueError, OverflowError):
                    raise OTLPExportError(
                        "OTLP collector returned an invalid partial success response"
                    ) from None
                warning = str(partial.get("errorMessage", partial.get("error_message", "")) or "")
    for value in headers.values():
        if value:
            warning = warning.replace(value, "[REDACTED]")
    warning = _truncate(str(redact(warning)), 500)
    if rejected:
        suffix = f": {warning}" if warning else ""
        raise OTLPExportError(f"OTLP collector rejected {rejected} span(s){suffix}")
    result: dict[str, Any] = {"endpoint": shown, "rejected_spans": 0}
    if warning:
        warnings.warn(f"OTLP collector warning: {warning}", RuntimeWarning, stacklevel=3)
        result["warning"] = warning
    return result


def build_otlp(
    run: Run | str,
    *,
    store: Store | None = None,
    include_children: bool = True,
    content: str = "tools",
    max_attr_length: int = DEFAULT_MAX_ATTR_LENGTH,
    service_name: str | None = None,
) -> dict[str, Any]:
    """Build an OTLP/JSON trace: one root span for the run and a child span for every step.

    content is "tools" (tool names, arguments and results), "all" (also LLM
    messages and run input/output) or "none" (no recorded content). Content is
    redacted and truncated to max_attr_length characters.
    """
    if content not in _CONTENT:
        raise OTLPExportError("content must be tools, all or none")
    if (
        isinstance(max_attr_length, bool)
        or not isinstance(max_attr_length, int)
        or max_attr_length < 1
    ):
        raise OTLPExportError("max_attr_length must be a positive integer")
    loaded, store = _resolve(run, store)
    runs = otel.linked_runs(loaded, store=store, include_children=include_children)
    payload = otel.to_otlp(loaded, store=store, include_children=include_children)
    resource = payload["resourceSpans"][0]
    spans: list[dict[str, Any]] = resource["scopeSpans"][0]["spans"]

    trace_id = spans[0]["traceId"]
    if int(trace_id, 16) == 0:
        trace_id = hashlib.sha256(f"crashlab.trace:{loaded.run_id}".encode()).hexdigest()[:32]

    used: set[str] = set()

    def unique(candidate: str, key: str) -> str:
        candidate = candidate.lower()
        attempt = 0
        while candidate in used or int(candidate, 16) == 0:
            candidate = hashlib.sha256(f"crashlab.otlp:{key}:{attempt}".encode()).hexdigest()[:16]
            attempt += 1
        used.add(candidate)
        return candidate

    # to_otlp emits, for each run, its root followed by its steps ordered by index.
    entries: list[tuple[Run, dict[str, Any], list[tuple[Step, dict[str, Any]]]]] = []
    cursor = 0
    for item in runs:
        root = spans[cursor]
        cursor += 1
        root["spanId"] = unique(root["spanId"], f"run:{item.run_id}")
        children = []
        for step in sorted(item.steps, key=lambda s: s.idx):
            span = spans[cursor]
            cursor += 1
            span["spanId"] = unique(span["spanId"], f"step:{item.run_id}:{step.idx}")
            children.append((step, span))
        entries.append((item, root, children))

    order = {entry[0].run_id: i for i, entry in enumerate(entries)}

    def add_content(span: dict[str, Any], key: str, value: Any) -> None:
        if value is not None:
            _set(span, key, _content(value))

    for position, (item, root, children) in enumerate(entries):
        start, end = otel._run_window(item)
        root_start, root_end = _ns(start), _ns(end)

        if position == 0:
            root.pop("parentSpanId", None)
        else:
            parent_id = item.parent_run
            root["parentSpanId"] = entries[0][1]["spanId"]
            if parent_id and parent_id in order and order[parent_id] < position:
                parent_run, parent_root, parent_children = entries[order[parent_id]]
                root["parentSpanId"] = parent_root["spanId"]
                wanted = otel._parent_span_for_child(item, parent_run)
                for pstep, pspan in parent_children:
                    if otel._step_span_id(parent_run, pstep) == wanted:
                        root["parentSpanId"] = pspan["spanId"]
                        break

        if item.error is not None:
            _set(root, "error.type", item.error.type)
        elif root["status"]["code"] == 2:
            _set(root, "error.type", "_OTHER")
        if content == "all":
            if item.input:
                add_content(root, "input.value", item.input)
            add_content(root, "output.value", item.output)
        for event in root.get("events", []):
            event["timeUnixNano"] = str(root_end)

        for step, span in children:
            span["parentSpanId"] = root["spanId"]
            s, e = _step_window(item, step)
            span["startTimeUnixNano"], span["endTimeUnixNano"] = str(s), str(e)
            root_start, root_end = min(root_start, s), max(root_end, e)
            attrs = step.attributes or {}
            request = step.request or {}
            response = step.response or {}
            _set(
                span,
                "gen_ai.operation.name",
                attrs.get("gen_ai.operation.name") or step.operation,
            )

            if step.operation in ("chat", "embeddings"):
                provider = otel._provider(step)
                if provider:
                    _set(span, "gen_ai.system", provider)
                    _set(span, "gen_ai.provider.name", provider)
                params = request.get("params")
                params = params if isinstance(params, Mapping) else {}
                model = otel._model(step, "request")
                fallback = params.get("model") or request.get("model")
                if not attrs.get("gen_ai.request.model") and isinstance(fallback, str) and fallback:
                    model = fallback
                if model:
                    _set(span, "gen_ai.request.model", model)
                for param in ("temperature", "top_p", "top_k", "max_tokens"):
                    key = f"gen_ai.request.{param}"
                    value = params.get(param, attrs.get(key))
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        _set(span, key, value)
                usage = response.get("usage")
                usage = usage if isinstance(usage, Mapping) else {}
                for direction, legacy in (
                    ("input", "prompt_tokens"),
                    ("output", "completion_tokens"),
                ):
                    key = f"gen_ai.usage.{direction}_tokens"
                    _drop(span, key)
                    for candidate in (
                        attrs.get(key),
                        usage.get(f"{direction}_tokens"),
                        usage.get(legacy),
                        attrs.get(f"gen_ai.usage.{legacy}"),
                    ):
                        count = _token(candidate)
                        if count is not None:
                            _set(span, key, count)
                            break
                if isinstance(response.get("id"), str) and response["id"]:
                    _set(span, "gen_ai.response.id", response["id"])
                finish = response.get("finish_reasons")
                if not isinstance(finish, list) or not finish:
                    one = response.get("finish_reason")
                    finish = [one] if isinstance(one, str) and one else []
                if finish:
                    _set(span, "gen_ai.response.finish_reasons", [str(f) for f in finish])
                if content == "all" and step.operation == "chat":
                    add_content(span, "gen_ai.input.messages", request.get("messages"))
                    add_content(span, "gen_ai.output.messages", response.get("messages"))
                    if request.get("system"):
                        add_content(
                            span,
                            "gen_ai.system_instructions",
                            [{"type": "text", "content": _plain(request["system"])}],
                        )

            if step.operation == "execute_tool":
                tool_name = attrs.get("gen_ai.tool.name")
                if not isinstance(tool_name, str) or not tool_name:
                    tool_name = step.name
                _set(span, "gen_ai.tool.name", tool_name)
                _set(span, "gen_ai.tool.type", "function")
                if content != "none":
                    args = request.get("args", attrs.get("gen_ai.tool.call.arguments", {}))
                    add_content(span, "gen_ai.tool.call.arguments", args)
                    if "result" in response:
                        add_content(span, "gen_ai.tool.call.result", response["result"])

            if step.error is not None:
                span["status"] = {
                    "code": 2,
                    "message": step.error.message or step.error.type or "step error",
                }
                _set(span, "error.type", step.error.type)
            elif span["status"]["code"] == 2:
                _set(span, "error.type", "_OTHER")
            for event in span.get("events", []):
                event["timeUnixNano"] = str(e)

        root["startTimeUnixNano"] = str(root_start)
        root["endTimeUnixNano"] = str(max(root_start, root_end))

    # Parent runs enclose their exported child runs.
    for position in range(len(entries) - 1, 0, -1):
        item, root, _ = entries[position]
        parent_index = order.get(item.parent_run or "", 0)
        if parent_index >= position:
            parent_index = 0
        target = entries[parent_index][1]
        target["startTimeUnixNano"] = str(
            min(int(target["startTimeUnixNano"]), int(root["startTimeUnixNano"]))
        )
        target["endTimeUnixNano"] = str(
            max(int(target["endTimeUnixNano"]), int(root["endTimeUnixNano"]))
        )

    for span in spans:
        span["traceId"] = trace_id
        span["flags"] = 1  # sampled
        span["name"] = _truncate(str(redact(span["name"])), 256)
        truncated = _clean_attrs(span["attributes"], max_attr_length)
        for event in span.get("events", []):
            truncated |= _clean_attrs(event.get("attributes", []), max_attr_length)
        status = span["status"]
        if "message" in status:
            message = str(redact(str(status["message"])))
            truncated |= len(message) > max_attr_length
            status["message"] = _truncate(message, max_attr_length)
        if truncated:
            _set(span, "crashlab.content.truncated", True)

    service = service_name or os.environ.get("OTEL_SERVICE_NAME") or "crashlab"
    _set(resource["resource"], "service.name", service)
    _clean_attrs(resource["resource"]["attributes"], max_attr_length)
    return payload


def _save(payload: dict[str, Any], path: str | os.PathLike[str]) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return dest


def write_otlp(
    run: Run | str,
    path: str | os.PathLike[str],
    *,
    store: Store | None = None,
    include_children: bool = True,
    content: str = "tools",
    max_attr_length: int = DEFAULT_MAX_ATTR_LENGTH,
    service_name: str | None = None,
) -> Path:
    """Write a run as an OTLP/JSON file and return its path."""
    payload = build_otlp(
        run,
        store=store,
        include_children=include_children,
        content=content,
        max_attr_length=max_attr_length,
        service_name=service_name,
    )
    return _save(payload, path)


def export_otlp(
    run: Run | str,
    endpoint: str | None = None,
    *,
    headers: Headers | None = None,
    path: str | os.PathLike[str] | None = None,
    store: Store | None = None,
    include_children: bool = True,
    content: str = "tools",
    max_attr_length: int = DEFAULT_MAX_ATTR_LENGTH,
    service_name: str | None = None,
    timeout: float = 10.0,
    retries: int = 2,
    encoding: str | None = None,
) -> dict[str, Any]:
    """Export a run (or a stored run id) as an OpenTelemetry trace.

    By default the trace is POSTed as OTLP/HTTP JSON. Without endpoint, the standard
    OTEL_EXPORTER_OTLP_* environment variables are used, then http://localhost:4318.
    Pass path to write an OTLP/JSON file instead. A stored run id includes linked child
    runs; pass store to include them for an already loaded Run.
    """
    mapping: dict[str, Any] = {
        "store": store,
        "include_children": include_children,
        "content": content,
        "max_attr_length": max_attr_length,
        "service_name": service_name,
    }
    if path is not None:
        if endpoint is not None or headers is not None or encoding is not None:
            raise OTLPExportError("path cannot be combined with endpoint or headers")
        payload = build_otlp(run, **mapping)
        dest = _save(payload, path)
        spans = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
        return {"path": str(dest), "trace_id": spans[0]["traceId"], "spans": len(spans)}

    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise OTLPExportError("timeout must be a positive number of seconds")
    if isinstance(retries, bool) or not isinstance(retries, int) or not 0 <= retries <= 10:
        raise OTLPExportError("retries must be an integer between 0 and 10")

    url = _endpoint(endpoint)
    explicit = _parse_headers(headers)
    mode = encoding
    if mode is None:
        protocol = (
            os.environ.get("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", "").strip()
            or os.environ.get("OTEL_EXPORTER_OTLP_PROTOCOL", "").strip()
        )
        mode = {
            "": "auto",
            "http/json": "json",
            "http/protobuf": "protobuf",
        }.get(protocol.lower(), "unsupported")
    if mode not in ("auto", "json", "protobuf"):
        raise OTLPExportError("OTLP encoding must be auto, json or protobuf; gRPC is not supported")
    env_configured = bool(
        os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "").strip()
        or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
    )
    use_env_headers = True
    if endpoint is not None and env_configured:
        # Do not send credentials configured for one collector to a different host.
        use_env_headers = _origin(url) == _origin(_endpoint(None))
    env_headers: dict[str, str] = {}
    if use_env_headers:
        env_headers = _merge_headers(
            _parse_headers(os.environ.get("OTEL_EXPORTER_OTLP_HEADERS", ""), env=True),
            _parse_headers(os.environ.get("OTEL_EXPORTER_OTLP_TRACES_HEADERS", ""), env=True),
        )
    merged = _merge_headers(env_headers, explicit)
    payload = build_otlp(run, **mapping)
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    if len(body) > _MAX_REQUEST:
        raise OTLPExportError("OTLP request exceeds 64 MiB; export without child runs or content")
    used = "protobuf" if mode == "protobuf" else "json"
    try:
        if used == "protobuf":
            body = _otlp_proto.encode(payload)
            if len(body) > _MAX_REQUEST:
                raise OTLPExportError(
                    "OTLP request exceeds 64 MiB; export without child runs or content"
                )
            result = _send(body, url, merged, float(timeout), retries, protobuf=True)
        else:
            result = _send(body, url, merged, float(timeout), retries, fallback=mode == "auto")
    except _UnsupportedJSON:
        # The collector rejected the JSON content type (Arize Phoenix does this).
        used = "protobuf"
        body = _otlp_proto.encode(payload)
        if len(body) > _MAX_REQUEST:
            raise OTLPExportError(
                "OTLP request exceeds 64 MiB; export without child runs or content"
            ) from None
        result = _send(body, url, merged, float(timeout), retries, protobuf=True)
    spans = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
    return {**result, "encoding": used, "trace_id": spans[0]["traceId"], "spans": len(spans)}
