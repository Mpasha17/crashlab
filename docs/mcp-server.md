# MCP server: let your coding agent debug your agent

`crashlab mcp-server` exposes your recorded runs to coding agents (Cursor, Claude Code,
Codex, anything that speaks the [Model Context Protocol](https://modelcontextprotocol.io))
so they can find out why an agent failed, without you pasting traces into a chat.

This is the opposite direction of [`crashlab.integrations.mcp`](integrations.md), which
*records* the tool calls of an MCP client. Here crashlab is the server.

- Zero extra dependencies: JSON-RPC 2.0 over stdio is implemented by hand, and the `mcp`
  package is never imported, even if it is installed.
- Read-only by default. Nothing is written to the store and no LLM is called.
- Secrets never leave: every payload goes through the redaction that `crashlab bundle` and
  `crashlab audit-secrets` use, and is cut to about 60 KB.
- Protocol version `2025-06-18`; `2025-03-26` and `2024-11-05` clients are accepted.

## Setup

Print the snippet for your client and paste it in:

```bash
crashlab mcp-server --print-config cursor
crashlab mcp-server --print-config claude
crashlab mcp-server --print-config codex
```

Add `--store PATH` to pin a store directory (default: `$CRASHLAB_DIR` or `./.crashlab`) and
`--allow-exec` to turn on the two tools that run your code. They go into the snippet.

### Cursor: `.cursor/mcp.json`

```json
{
  "mcpServers": {
    "crashlab": { "command": "crashlab", "args": ["mcp-server"] }
  }
}
```

### Claude Code: `.mcp.json` (or `claude mcp add crashlab -- crashlab mcp-server`)

```json
{
  "mcpServers": {
    "crashlab": { "type": "stdio", "command": "crashlab", "args": ["mcp-server"] }
  }
}
```

### Codex: `~/.codex/config.toml`

```toml
[mcp_servers.crashlab]
command = "crashlab"
args = ["mcp-server"]
```

The client starts the server itself; you never run it by hand. If `crashlab` is not on the
client's `PATH`, use the full path (`which crashlab`) or `uvx crashlab mcp-server`.

## Tools

| Tool | What it returns |
| --- | --- |
| `list_runs` | Recent runs: status, outcome, steps, cost. Filters `name`, `status`, `since`, `flagged`, `limit`. |
| `show_run` | A run's summary (usage, findings, diagnosis) and a digest of every step. |
| `get_step` | One step in full: request, response, error. |
| `diagnose_run` | The heuristic diagnosis: failure label, culprit step, root cause, evidence. No LLM. |
| `check_run` | The runtime checks (loops, ignored tool errors, budgets ...) computed now. Nothing is stored. |
| `diff_runs` | Two runs side by side: first divergence, tool sequence, findings. |
| `triage` | Failure clusters, biggest first, each with a diagnosis of its representative. |
| `search_runs` | Text search over prompts, outputs, tool args and results, with filters. |
| `fleet_stats` | Pass rate, cost, latency percentiles and tool error rates. |
| `anomalies` | Runs, steps and shifts that are unusually expensive, slow, large or failing. |
| `suggest_fix` | The diagnosis, the patches already stored for the run and its past repair attempts. Offline. |
| `verify_patch` | `--allow-exec` only. Fork the run with a stored fix `k` times and give a verdict. |
| `replay_run` | `--allow-exec` only. Re-execute the run offline from its recording. |

Run ids accept a unique prefix or `last`. A tool that fails returns `isError: true` with a
message the model can act on (unknown run, bad filter ...), not a protocol error.

`verify_patch` and `replay_run` import and run your agent's code and write forks and
replays into the store, so they are absent from `tools/list` unless you start the server
with `--allow-exec`. Only enable that for a store and a repository you trust.

## Resources

- `crashlab://runs/{id}`: the run summary and step digest (also listed by `resources/list`).
- `crashlab://runs/{id}/steps/{n}`: one step in full.

## A typical session

> "Why did last night's refund-bot runs fail?"

The agent calls `triage` to see the failure clusters, `show_run` on a representative run,
`get_step` on the culprit, `diagnose_run` for the label and evidence, `diff_runs` against a
passing run, and `suggest_fix`. It edits your prompt or tool code and you check the change
with `crashlab verify` (or `verify_patch`).

## Protocol details

- Newline-delimited JSON on stdin and stdout, one message per line. Logs go to stderr only.
- Methods: `initialize`, `ping`, `tools/list`, `tools/call`, `resources/list`,
  `resources/templates/list`, `resources/read`; notifications `notifications/initialized`
  and `notifications/cancelled`.
- JSON-RPC errors: `-32700` parse error, `-32600` invalid request, `-32601` unknown method,
  `-32602` bad params or unknown tool, `-32002` unknown resource.
- Results over the size cap are shortened (long strings and lists first) and marked
  `_truncated`.

Python:

```python
from crashlab.mcp_server import Server

srv = Server(store=".crashlab", allow_exec=False)
reply = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
```
