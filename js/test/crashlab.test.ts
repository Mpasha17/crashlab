import { describe, it, expect, beforeEach } from "vitest";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { record, replay, wrap, tool, load, redact, DivergenceError } from "../src/index.js";

let dir: string;
beforeEach(() => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), "crashlab-js-"));
});

function fakeOpenAI(opts: { fail?: boolean } = {}) {
  const calls = { n: 0 };
  const client = {
    chat: {
      completions: {
        create: async (body: any) => {
          calls.n++;
          if (opts.fail) {
            const e: any = new Error("rate limited");
            e.status = 429;
            throw e;
          }
          if (body.stream) {
            return (async function* () {
              yield { id: "c1", object: "chat.completion.chunk", model: body.model, choices: [{ index: 0, delta: { role: "assistant", content: "Hel" }, finish_reason: null }] };
              yield { id: "c1", object: "chat.completion.chunk", model: body.model, choices: [{ index: 0, delta: { content: "lo" }, finish_reason: "stop" }] };
              yield { id: "c1", object: "chat.completion.chunk", model: body.model, choices: [], usage: { prompt_tokens: 5, completion_tokens: 2, total_tokens: 7 } };
            })();
          }
          const last = body.messages[body.messages.length - 1];
          if (last.role === "tool") {
            return { id: "c2", object: "chat.completion", model: body.model, choices: [{ index: 0, message: { role: "assistant", content: "It is sunny" }, finish_reason: "stop" }], usage: { prompt_tokens: 20, completion_tokens: 4, total_tokens: 24 } };
          }
          return {
            id: "c0", object: "chat.completion", model: body.model,
            choices: [{ index: 0, message: { role: "assistant", content: null, tool_calls: [{ id: "call_1", type: "function", function: { name: "get_weather", arguments: '{"city": "Paris"}' } }] }, finish_reason: "tool_calls" }],
            usage: { prompt_tokens: 10, completion_tokens: 4, total_tokens: 14 },
          };
        },
      },
    },
    responses: {
      create: async (body: any) => {
        calls.n++;
        if (body.stream) {
          return (async function* () {
            yield { type: "response.created", response: { id: "r2", object: "response", status: "in_progress", output: [] } };
            yield { type: "response.output_text.delta", delta: "Hi" };
            yield { type: "response.completed", response: { id: "r2", object: "response", model: body.model, status: "completed", output: [{ type: "message", role: "assistant", content: [{ type: "output_text", text: "Hi" }] }], usage: { input_tokens: 3, output_tokens: 1, total_tokens: 4 } } };
          })();
        }
        return { id: "r1", object: "response", model: body.model, status: "completed", output: [{ type: "message", role: "assistant", content: [{ type: "output_text", text: "It is sunny" }] }], usage: { input_tokens: 7, output_tokens: 3, total_tokens: 10 } };
      },
    },
  };
  return { client, calls };
}

const getWeather = tool(async ({ city }: { city: string }) => ({ city, temp: 21 }), { name: "get_weather" });

async function agent(client: any) {
  const messages: any[] = [{ role: "system", content: "You help." }, { role: "user", content: "weather in Paris?" }];
  const r = await client.chat.completions.create({ model: "gpt-4o-mini", messages, temperature: 0.2 });
  const call = r.choices[0].message.tool_calls[0];
  const w = await getWeather(JSON.parse(call.function.arguments));
  messages.push(r.choices[0].message, { role: "tool", tool_call_id: call.id, content: JSON.stringify(w) });
  const r2 = await client.chat.completions.create({ model: "gpt-4o-mini", messages });
  return r2.choices[0].message.content;
}

describe("record", () => {
  it("records chat + tool steps in the Python on-disk format", async () => {
    const { client } = fakeOpenAI();
    const c = wrap(client);
    const out = await record("agent", () => agent(c), { dir, input: { q: "x" } });
    expect(out).toBe("It is sunny");
    const run = load("last", dir);
    expect(run.status).toBe("ok");
    expect(run.output).toBe("It is sunny");
    expect(run.input).toEqual({ q: "x" });
    expect(run.steps.map((s) => s.operation)).toEqual(["chat", "execute_tool", "chat"]);
    expect(run.usage.llm_calls).toBe(2);
    expect(run.usage.tool_calls).toBe(1);
    expect(run.usage.input_tokens).toBe(30);
    const lines = fs.readFileSync(path.join(dir, "runs", run.run_id, "cassette.jsonl"), "utf8").trim().split("\n").map((l) => JSON.parse(l));
    expect(Object.keys(lines[0]).slice(0, 4)).toEqual(["seq", "op", "name", "hash"]);
    expect(lines[0].request.system).toBe("You help.");
    expect(lines[0].response.tool_calls[0].arguments).toEqual({ city: "Paris" });
    expect(lines[1].request.args).toEqual({ city: "Paris" });
    expect(lines[1].response.result).toEqual({ city: "Paris", temp: 21 });
    expect(lines[0].attributes["crashlab.api"]).toBe("openai.chat.completions");
    expect(fs.existsSync(path.join(dir, "index.sqlite"))).toBe(true);
  });

  it("records errors and rethrows", async () => {
    const { client } = fakeOpenAI({ fail: true });
    const c = wrap(client);
    await expect(record("boom", () => c.chat.completions.create({ model: "m", messages: [] }), { dir })).rejects.toThrow("rate limited");
    const run = load("last", dir);
    expect(run.status).toBe("error");
    expect(run.steps[0].error?.status_code).toBe(429);
  });

  it("records tool errors", async () => {
    const bad = tool(() => {
      throw new TypeError("nope");
    }, { name: "bad" });
    await expect(record("t", () => bad(), { dir })).rejects.toThrow("nope");
    const run = load("last", dir);
    expect(run.steps[0].error?.type).toBe("TypeError");
    expect(run.steps[0].error?.is_tool_error).toBe(true);
  });

  it("does not record outside a run", async () => {
    const { client, calls } = fakeOpenAI();
    const c = wrap(client);
    await c.responses.create({ model: "m", input: "hi" });
    expect(calls.n).toBe(1);
    expect(fs.existsSync(path.join(dir, "runs"))).toBe(false);
  });

  it("keeps async context across concurrent runs", async () => {
    const t = tool(async (x: number) => x * 2, { name: "dbl" });
    await Promise.all([
      record("a", async () => { await t(1); await new Promise((r) => setTimeout(r, 10)); await t(2); }, { dir }),
      record("b", async () => { await t(3); }, { dir }),
    ]);
    const ids = fs.readdirSync(path.join(dir, "runs"));
    const counts = ids.map((id) => load(id, dir)).map((r) => [r.name, r.steps.length]).sort();
    expect(counts).toEqual([["a", 2], ["b", 1]]);
  });
});

describe("streams and other APIs", () => {
  it("records streamed chat completions", async () => {
    const { client } = fakeOpenAI();
    const c = wrap(client);
    let text = "";
    await record("s", async () => {
      const s: any = await c.chat.completions.create({ model: "gpt-4o-mini", messages: [{ role: "user", content: "hi" }], stream: true });
      for await (const ch of s) if (ch.choices[0]) text += ch.choices[0].delta.content ?? "";
    }, { dir });
    expect(text).toBe("Hello");
    const st = load("last", dir).steps[0];
    expect(st.attributes["crashlab.stream"]).toBe(true);
    expect(st.attributes["crashlab.stream.chunks"]).toBe(3);
    expect(st.response?.messages[0].parts[0].content).toBe("Hello");
    expect(st.response?.usage.total_tokens).toBe(7);
  });

  it("records responses API, streaming and not", async () => {
    const { client } = fakeOpenAI();
    const c = wrap(client);
    await record("r", async () => {
      await c.responses.create({ model: "gpt-4o-mini", instructions: "sys", input: "hello" });
      const s: any = await c.responses.create({ model: "gpt-4o-mini", input: "hello", stream: true });
      for await (const _ of s) void _;
    }, { dir });
    const steps = load("last", dir).steps;
    expect(steps[0].request.system).toBe("sys");
    expect(steps[0].response?.messages[0].parts[0].content).toBe("It is sunny");
    expect(steps[1].response?.messages[0].parts[0].content).toBe("Hi");
  });

  it("records anthropic messages", async () => {
    const client = {
      messages: {
        create: async (body: any) => {
          if (body.stream)
            return (async function* () {
              yield { type: "message_start", message: { id: "m1", type: "message", role: "assistant", model: "claude", content: [], usage: { input_tokens: 9, output_tokens: 1 } } };
              yield { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } };
              yield { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "Hi" } };
              yield { type: "content_block_stop", index: 0 };
              yield { type: "message_delta", delta: { stop_reason: "end_turn" }, usage: { output_tokens: 2 } };
              yield { type: "message_stop" };
            })();
          return { id: "m0", type: "message", role: "assistant", model: "claude", content: [{ type: "text", text: "Let me check" }, { type: "tool_use", id: "toolu_1", name: "get_weather", input: { city: "Paris" } }], stop_reason: "tool_use", usage: { input_tokens: 12, output_tokens: 6 } };
        },
      },
    };
    const c = wrap(client);
    await record("an", async () => {
      await c.messages.create({ model: "claude", max_tokens: 100, system: "Be nice", messages: [{ role: "user", content: "weather?" }] });
      const s: any = await c.messages.create({ model: "claude", max_tokens: 100, messages: [{ role: "user", content: "hi" }], stream: true });
      for await (const _ of s) void _;
    }, { dir });
    const steps = load("last", dir).steps;
    expect(steps[0].request.system).toBe("Be nice");
    expect(steps[0].response?.finish_reason).toBe("tool_calls");
    expect(steps[0].response?.tool_calls[0].name).toBe("get_weather");
    expect(steps[1].response?.messages[0].parts[0].content).toBe("Hi");
    expect(steps[1].response?.usage.input_tokens).toBe(9);
  });
});

describe("replay", () => {
  it("serves recorded results with no live calls", async () => {
    const { client, calls } = fakeOpenAI();
    const c = wrap(client);
    await record("agent", () => agent(c), { dir });
    const before = calls.n;
    const res = await replay("last", () => agent(c), { dir, checkOutput: true });
    expect(res.result).toBe("It is sunny");
    expect(calls.n).toBe(before);
    const rr = load(res.runId, dir);
    expect(rr.replay_of).toBe(res.sourceRunId);
    expect(rr.steps.every((s) => s.source === "cassette")).toBe(true);
  });

  it("replays streams", async () => {
    const { client, calls } = fakeOpenAI();
    const c = wrap(client);
    const go = async () => {
      let text = "";
      const s: any = await c.chat.completions.create({ model: "gpt-4o-mini", messages: [{ role: "user", content: "hi" }], stream: true });
      for await (const ch of s) if (ch.choices[0]) text += ch.choices[0].delta.content ?? "";
      return text;
    };
    await record("s", go, { dir });
    const n = calls.n;
    const res = await replay("last", go, { dir });
    expect(res.result).toBe("Hello");
    expect(calls.n).toBe(n);
  });

  it("raises DivergenceError when the request changes", async () => {
    const { client } = fakeOpenAI();
    const c = wrap(client);
    await record("agent", () => agent(c), { dir });
    await expect(
      replay("last", () => c.chat.completions.create({ model: "gpt-4o-mini", messages: [{ role: "user", content: "different" }] }), { dir }),
    ).rejects.toBeInstanceOf(DivergenceError);
  });

  it("raises when recorded steps are not replayed", async () => {
    const { client } = fakeOpenAI();
    const c = wrap(client);
    await record("agent", () => agent(c), { dir });
    await expect(replay("last", async () => "nothing", { dir })).rejects.toThrow(/not made/);
  });

  it("replays recorded errors", async () => {
    const { client } = fakeOpenAI({ fail: true });
    const c = wrap(client);
    const go = () => c.chat.completions.create({ model: "m", messages: [] });
    await record("boom", go, { dir }).catch(() => {});
    await expect(replay("last", go, { dir })).rejects.toThrow("rate limited");
  });
});

describe("redaction", () => {
  it("redacts keys and values like Python", () => {
    const out = redact({
      api_key: "abc",
      max_tokens: 5,
      nested: { Authorization: "Bearer abcdefghijk" },
      text: "use sk-abcdefghijklmnopqrstuvwxyz1234 and AKIAABCDEFGHIJKLMNOP",
      url: "https://u:pw123@host/x?api_key=zzzzz",
      list: ["Authorization", "secret"],
      secretary: "ok",
    });
    expect(out.api_key).toBe("[REDACTED]");
    expect(out.max_tokens).toBe(5);
    expect(out.nested.Authorization).toBe("[REDACTED]");
    expect(out.text).toBe("use [REDACTED] and [REDACTED]");
    expect(out.url).toBe("https://u:[REDACTED]@host/x?api_key=[REDACTED]");
    expect(out.list).toEqual(["Authorization", "[REDACTED]"]);
    expect(out.secretary).toBe("ok");
  });

  it("redacts secrets before writing", async () => {
    const t = tool(async () => ({ key: "sk-abcdefghijklmnopqrstuvwxyz1234", note: "token " + "gsk_" + "abcdefghijklmnopqrstuvwxyz" }), { name: "leak" });
    await record("leak", () => t(), { dir });
    const run = load("last", dir);
    const txt = fs.readFileSync(path.join(dir, "runs", run.run_id, "cassette.jsonl"), "utf8");
    expect(txt).not.toContain("sk-abcdefghijklmnopqrstuvwxyz1234");
    expect(txt).not.toContain("" + "gsk_" + "abcdefghijklmnopqrstuvwxyz");
    expect(txt).toContain("[REDACTED]");
  });
});
