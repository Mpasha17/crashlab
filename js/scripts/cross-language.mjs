// Record runs with the JS SDK, then read them with the Python crashlab CLI.
// Usage: CRASHLAB_PY=/path/to/venv/bin/crashlab node scripts/cross-language.mjs
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { record, replay, wrap, tool, load } from "../dist/index.js";

const py = process.env.CRASHLAB_PY || "crashlab";
const python = process.env.CRASHLAB_PYTHON || path.join(path.dirname(py), "python");
const dir = fs.mkdtempSync(path.join(os.tmpdir(), "crashlab-xlang-"));
let failures = 0;
function check(cond, msg) {
  console.log(`${cond ? "OK  " : "FAIL"} ${msg}`);
  if (!cond) failures++;
}
function cli(...args) {
  const r = spawnSync(py, args, { encoding: "utf8", env: { ...process.env, CRASHLAB_DIR: dir, NO_COLOR: "1" } });
  return { code: r.status, out: (r.stdout || "") + (r.stderr || "") };
}

const client = wrap({
  chat: {
    completions: {
      create: async (body) => {
        if (body.stream) {
          return (async function* () {
            yield { id: "c1", object: "chat.completion.chunk", model: body.model, choices: [{ index: 0, delta: { role: "assistant", content: "Hel" }, finish_reason: null }] };
            yield { id: "c1", object: "chat.completion.chunk", model: body.model, choices: [{ index: 0, delta: { content: "lo" }, finish_reason: "stop" }] };
            yield { id: "c1", object: "chat.completion.chunk", model: body.model, choices: [], usage: { prompt_tokens: 5, completion_tokens: 2, total_tokens: 7 } };
          })();
        }
        const last = body.messages[body.messages.length - 1];
        if (last.role === "tool")
          return { id: "c2", object: "chat.completion", model: body.model, choices: [{ index: 0, message: { role: "assistant", content: "It is sunny" }, finish_reason: "stop" }], usage: { prompt_tokens: 20, completion_tokens: 4, total_tokens: 24 } };
        return { id: "c0", object: "chat.completion", model: body.model, choices: [{ index: 0, message: { role: "assistant", content: null, tool_calls: [{ id: "call_1", type: "function", function: { name: "get_weather", arguments: '{"city": "Paris"}' } }] }, finish_reason: "tool_calls" }], usage: { prompt_tokens: 10, completion_tokens: 4, total_tokens: 14 } };
      },
    },
  },
  responses: {
    create: async (body) => ({ id: "r1", object: "response", model: body.model, status: "completed", output: [{ type: "message", role: "assistant", content: [{ type: "output_text", text: "It is sunny" }] }], usage: { input_tokens: 7, output_tokens: 3, total_tokens: 10 } }),
  },
});
const anthropic = wrap({
  messages: {
    create: async () => ({ id: "m0", type: "message", role: "assistant", model: "claude-3-5-haiku", content: [{ type: "text", text: "Let me check" }, { type: "tool_use", id: "toolu_1", name: "get_weather", input: { city: "Paris" } }], stop_reason: "tool_use", usage: { input_tokens: 12, output_tokens: 6 } }),
  },
});
const getWeather = tool(async ({ city }) => ({ city, temp: 21, api_key: "sk-abcdefghijklmnopqrstuvwxyz1234" }), { name: "get_weather" });

async function agent() {
  const messages = [{ role: "system", content: "You help." }, { role: "user", content: "weather in Paris?" }];
  const r = await client.chat.completions.create({ model: "gpt-4o-mini", messages, temperature: 0.2 });
  const call = r.choices[0].message.tool_calls[0];
  const w = await getWeather(JSON.parse(call.function.arguments));
  messages.push(r.choices[0].message, { role: "tool", tool_call_id: call.id, content: JSON.stringify(w) });
  const r2 = await client.chat.completions.create({ model: "gpt-4o-mini", messages });
  const s = await client.chat.completions.create({ model: "gpt-4o-mini", messages: [{ role: "user", content: "hi" }], stream: true });
  for await (const _ of s) void _;
  await client.responses.create({ model: "gpt-4o-mini", instructions: "sys", input: "hello" });
  await anthropic.messages.create({ model: "claude-3-5-haiku", max_tokens: 100, system: "Be nice", messages: [{ role: "user", content: "weather?" }] });
  return r2.choices[0].message.content;
}

for (const backend of ["node", "python"]) {
  process.env.CRASHLAB_JS_SQLITE = backend;
  // fresh module state is not needed: backend choice is cached per Store, and each Store picks per construction;
  // use a separate directory per backend
}

const out = await record("js-agent", agent, { dir, input: { q: "weather" } });
check(out === "It is sunny", "JS agent ran");
const run = load("last", dir);
const rep = await replay("last", agent, { dir, checkOutput: true });
check(rep.result === "It is sunny", "JS strict replay matched");

let r = cli("ls");
check(r.code === 0 && r.out.includes("js-agent"), "crashlab ls lists the JS run");
r = cli("show", run.run_id);
check(r.code === 0 && r.out.includes("get_weather") && r.out.includes("gpt-4o-mini"), "crashlab show renders the JS run");
check(!r.out.includes("sk-abcdefghijklmnopqrstuvwxyz1234") && r.out.includes("[REDACTED]"), "secret is redacted in show");
if (process.env.VERBOSE) console.log(r.out);
r = cli("show", rep.runId);
check(r.code === 0, "crashlab show renders the JS replay run");
r = cli("diagnose", run.run_id, "--heuristic");
check(r.code === 0, "crashlab diagnose --heuristic reads the JS run");
if (process.env.VERBOSE) console.log(r.out);

// Python loads it through the library and validates the models
const code = `
import sys, json, crashlab
from crashlab.store import Store
s = Store(sys.argv[1])
for rid in sys.argv[2:]:
    run = s.load_run(rid)
    print(rid, run.status, len(run.steps), [st.operation for st in run.steps])
`;
const p = spawnSync(python, ["-c", code, dir, run.run_id, rep.runId], { encoding: "utf8" });
check(p.status === 0 && p.stdout.includes("execute_tool"), "Python Store.load_run validates the JS runs: " + (p.stdout + p.stderr).trim().replace(/\n/g, " | "));

// Compare normalization, request hashes and redaction with the Python implementation.
const cases = [
  { req: "normalizeOpenaiChatRequest", pyreq: "normalize_openai_chat_request", kwargs: { model: "gpt-4o-mini", temperature: 0.2, messages: [{ role: "system", content: "You help." }, { role: "user", content: "weather in Paris?" }, { role: "assistant", content: null, tool_calls: [{ id: "call_1", type: "function", function: { name: "get_weather", arguments: '{"city": "Paris"}' } }] }, { role: "tool", tool_call_id: "call_1", content: "{\"temp\": 21}" }], tools: [{ type: "function", function: { name: "get_weather", description: "w", parameters: { type: "object" } } }], tool_choice: "auto" },
    resp: { id: "c0", model: "gpt-4o-mini", choices: [{ index: 0, message: { role: "assistant", content: null, tool_calls: [{ id: "call_1", type: "function", function: { name: "get_weather", arguments: '{"city": "Paris"}' } }] }, finish_reason: "tool_calls" }], usage: { prompt_tokens: 10, completion_tokens: 4, total_tokens: 14 } }, norm: "normalizeOpenaiChatResponse", pynorm: "normalize_openai_chat_response" },
  { req: "normalizeAnthropicRequest", pyreq: "normalize_anthropic_request", kwargs: { model: "claude", max_tokens: 100, system: "Be nice", stop_sequences: "END", messages: [{ role: "user", content: "hi" }, { role: "assistant", content: [{ type: "tool_use", id: "toolu_1", name: "get_weather", input: { city: "Paris" } }] }, { role: "user", content: [{ type: "tool_result", tool_use_id: "toolu_1", content: "21C" }] }], tools: [{ name: "get_weather", description: "w", input_schema: { type: "object" } }] },
    resp: { id: "m0", model: "claude", content: [{ type: "text", text: "Let me check" }, { type: "tool_use", id: "toolu_1", name: "get_weather", input: { city: "Paris" } }], stop_reason: "tool_use", usage: { input_tokens: 12, output_tokens: 6 } }, norm: "normalizeAnthropicResponse", pynorm: "normalize_anthropic_response" },
  { req: "normalizeOpenaiResponsesRequest", pyreq: "normalize_openai_responses_request", kwargs: { model: "gpt-4o-mini", instructions: "sys", input: [{ role: "user", content: "hello" }, { type: "function_call", call_id: "c1", name: "f", arguments: "{\"a\":1}" }, { type: "function_call_output", call_id: "c1", output: "ok" }], max_output_tokens: 50 },
    resp: { id: "r1", model: "gpt-4o-mini", status: "completed", output: [{ type: "function_call", call_id: "c1", name: "f", arguments: "{\"a\": 1}" }], usage: { input_tokens: 7, output_tokens: 3, total_tokens: 10 } }, norm: "normalizeOpenaiResponsesResponse", pynorm: "normalize_openai_responses_response" },
];
const redactCases = [
  { api_key: "abc", max_tokens: 5, Authorization: "Bearer abcdefgh", secretary: "x", next_page_token: "abc", password: "", token: "t" },
  "use sk-abcdefghijklmnopqrstuvwxyz1234 and sk-proj-abcdefghijklmnopqrstuvwxyz",
  "AKIAABCDEFGHIJKLMNOP gh_abcdefghijklmnopqrstuvwxyz1234 github_pat_abcdefghijklmnopqrstuvwxyz xai-abcdefghijklmnopqrstuvwxyz",
  "AIzaSyA-abcdefghijklmnopqrstuvwxyz123456 xoxb-abcdefghijkl hf_abcdefghijklmnopqrstuvwxyz " + "gsk_" + "abcdefghijklmnopqrstuvwxyz" + " " + "AQ." + "Ab8RN6abcdefghijklmnopqrst",
  "https://user:pw123@host/p http://a:b@h/?api_key=zzzz&x=1&token=qqqq",
  "OPENAI_API_KEY=abcdef MY_TOKEN: 'xyzzy'",
  '{"apiKey": "abc123", "monkey": "banana", "password": "p w", "auth_token": "zzz"}',
  "Authorization: Basic dXNlcjpwYXNz", "bearer abcdefghij", "plain text",
  ["sk-proj-Ab3", "dE6gH9ijklmnopqrstuvwxyz"],
  [["Authorization", "Bearer zzzzzzzz"], ["Accept", "json"]],
];
const cmp = spawnSync(python, ["-c", `
import json, sys
from crashlab.capture import normalize as N
from crashlab.store.redact import redact
data = json.load(sys.stdin)
out = []
for c in data["cases"]:
    req = getattr(N, c["pyreq"])(c["kwargs"])
    out.append({"request": req, "hash": N.request_hash(redact(req)), "response": getattr(N, c["pynorm"])(c["resp"])[0]})
json.dump({"norm": out, "redact": [redact(x) for x in data["redact"]]}, sys.stdout)
`], { encoding: "utf8", input: JSON.stringify({ cases, redact: redactCases }) });
if (cmp.status !== 0) {
  check(false, "python compare failed: " + cmp.stderr);
} else {
  const pyOut = JSON.parse(cmp.stdout);
  const N = await import("../dist/normalize.js");
  const J = await import("../dist/json.js");
  const R = await import("../dist/redact.js");
  const eq = (a, b) => J.canonicalJson(a) === J.canonicalJson(b);
  cases.forEach((c, i) => {
    const req = N[c.req](c.kwargs);
    check(eq(req, pyOut.norm[i].request), `${c.req} matches Python` + (eq(req, pyOut.norm[i].request) ? "" : `
  js ${J.canonicalJson(req)}
  py ${J.canonicalJson(pyOut.norm[i].request)}`));
    const h = J.requestHash(R.redact(req));
    check(h === pyOut.norm[i].hash, `${c.req} request hash matches Python`);
    const resp = N[c.norm](c.resp)[0];
    check(eq(resp, pyOut.norm[i].response), `${c.norm} matches Python` + (eq(resp, pyOut.norm[i].response) ? "" : `
  js ${J.canonicalJson(resp)}
  py ${J.canonicalJson(pyOut.norm[i].response)}`));
  });
  redactCases.forEach((c, i) => {
    const js = R.redact(c);
    check(eq(js, pyOut.redact[i]), `redaction case ${i} matches Python` + (eq(js, pyOut.redact[i]) ? "" : `
  js ${JSON.stringify(js)}
  py ${JSON.stringify(pyOut.redact[i])}`));
  });
}

console.log(failures ? `${failures} failure(s)` : "all cross-language checks passed");
process.exit(failures ? 1 : 0);
