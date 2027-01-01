# Exporting runs to OpenTelemetry

Send recorded crashlab runs to Langfuse, Arize Phoenix, Jaeger, Honeycomb or any
OpenTelemetry Collector that accepts OTLP over HTTP with JSON. crashlab builds and
sends the trace with Python's standard library; no extra packages are needed.

## Send a run

```bash
crashlab export last --otlp
crashlab export last --otlp --endpoint http://localhost:4318
crashlab export last --otlp --endpoint http://localhost:6006 --headers "x-project-name=my-agent"
```

Repeat `--headers key=value` for more headers. A value may contain `=`, such as
base64 padding. You can also pass a comma-separated list in one option.

The endpoint can be the collector's base URL or the full trace URL. crashlab appends
`/v1/traces` unless the path already ends with it.

## Backends

| Backend | Command |
| --- | --- |
| Jaeger | `crashlab export last --otlp --endpoint http://localhost:4318` |
| Arize Phoenix | `crashlab export last --otlp --endpoint http://localhost:6006` |
| Langfuse | `crashlab export last --otlp --endpoint https://cloud.langfuse.com/api/public/otel` |
| Honeycomb | `crashlab export last --otlp --endpoint https://api.honeycomb.io` |

For authenticated backends, keep credentials out of your shell history by setting
the standard environment variables. Values in `OTEL_EXPORTER_OTLP_HEADERS` are
percent-decoded, so encode spaces and commas.

Langfuse uses HTTP Basic authentication with `public_key:secret_key`:

```bash
export OTEL_EXPORTER_OTLP_ENDPOINT=https://cloud.langfuse.com/api/public/otel
export OTEL_EXPORTER_OTLP_HEADERS="Authorization=Basic%20$LANGFUSE_AUTH_BASE64"
crashlab export last --otlp
```

`LANGFUSE_AUTH_BASE64` is the base64 encoding of your Langfuse public key and secret
key joined by a colon.

Honeycomb:

```bash
export OTEL_EXPORTER_OTLP_ENDPOINT=https://api.honeycomb.io
export OTEL_EXPORTER_OTLP_HEADERS="x-honeycomb-team=$HONEYCOMB_API_KEY"
crashlab export last --otlp
```

Arize Phoenix accepts only binary OTLP protobuf over HTTP. crashlab sends JSON first;
if the collector answers HTTP 415 (unsupported content type), it resends the same trace
as protobuf, also built with the standard library. Force an encoding with
`--otlp-encoding json` or `--otlp-encoding protobuf`. crashlab does not use gRPC; for a
gRPC-only receiver, forward traces through a local OpenTelemetry Collector.

## Environment variables

| Variable | Meaning |
| --- | --- |
| `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` | Exact trace URL, used as given. Takes priority over the generic endpoint. |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | Base URL; `/v1/traces` is appended. |
| `OTEL_EXPORTER_OTLP_HEADERS`, `OTEL_EXPORTER_OTLP_TRACES_HEADERS` | Comma-separated `key=value` headers. Trace-specific headers override generic ones; `--headers` overrides both. |
| `OTEL_EXPORTER_OTLP_PROTOCOL`, `OTEL_EXPORTER_OTLP_TRACES_PROTOCOL` | `http/json` or `http/protobuf`. By default crashlab uses JSON and falls back to protobuf on HTTP 415. |
| `OTEL_SERVICE_NAME` | Service name shown by the backend (default `crashlab`). |

`--endpoint` overrides the environment. With nothing configured, crashlab sends to
`http://localhost:4318/v1/traces`. If `--endpoint` names a different host from the one
configured in the environment, crashlab does not send the environment's headers there.

## Write a file

```bash
crashlab export last --format otlp-json -o file.json
```

The default filename is `<run_id>.otlp.json`. The file contains the same OTLP/JSON
request that `--otlp` sends, and `crashlab import file.json` can read it back.

The earlier `--format otel` export is unchanged: it nests each tool call under the
LLM call that requested it. `otlp-json` and `--otlp` put every step directly under
its run.

## What the trace contains

- One trace per export. The run is the root span (`gen_ai.operation.name=invoke_agent`).
- Every LLM call, tool call and other recorded step is a child span of the run.
- Linked child runs are included under the run or step that started them. Use
  `--no-children` to export only one run.
- Spans keep the original recorded start times and durations.
- LLM spans carry `gen_ai.system`, `gen_ai.provider.name`, `gen_ai.request.model`,
  `gen_ai.usage.input_tokens` and `gen_ai.usage.output_tokens` when available.
- Tool spans carry `gen_ai.tool.name`, `gen_ai.tool.call.arguments` and
  `gen_ai.tool.call.result`.
- Failed steps and runs have error status, `error.type` and an `exception` event.
- Trace and span IDs are derived from the recording, so exporting the same run again
  produces the same IDs.

## Privacy

Exported attributes are redacted with crashlab's redaction rules. String attributes
are limited to 1024 characters; change this with `--max-attr-length`. A span with
truncated text gets `crashlab.content.truncated=true`.

```bash
crashlab export last --otlp --content none   # no tool arguments, results or messages
crashlab export last --otlp --content all    # also LLM prompts and replies, run input and output
```

The default, `--content tools`, includes tool arguments and results but not LLM
messages. Error messages are included in every mode, redacted and truncated.

## Delivery

crashlab retries HTTP 408, 429, 502, 503 and 504 responses and connection failures
twice, honouring `Retry-After`. Each attempt waits up to 10 seconds; change this with
`--timeout`. Redirects are not followed, so authentication headers are not forwarded
to another address. Failed deliveries and spans rejected by the collector make the
command exit with a non-zero status. Both OTLP/HTTP JSON and OTLP/HTTP protobuf are supported.

## Python API

```python
import crashlab

run = crashlab.load("last")
result = crashlab.export_otlp(
    run,
    endpoint="http://localhost:4318",
    headers={"x-project-name": "my-agent"},
)
print(result["trace_id"], result["spans"])

crashlab.export_otlp("last", path="file.json")
```

Passing a stored run id such as `"last"` includes linked child runs. For a `Run`
object, pass `store=crashlab.Store()` to include them. Other keyword arguments are
`content`, `max_attr_length`, `service_name`, `include_children`, `timeout` and
`retries` and `encoding` (`auto`, `json` or `protobuf`). Failures raise `crashlab.OTLPExportError`.

To get the payload without sending or writing it:

```python
from crashlab.otlp_export import build_otlp

payload = build_otlp("last")
```
