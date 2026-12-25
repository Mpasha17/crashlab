/** wrap() against the real `openai` and `@anthropic-ai/sdk` npm packages, talking to a local fake HTTP server. */
import { describe, it, expect, beforeEach, afterEach } from "vitest";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import OpenAI from "openai";
import Anthropic from "@anthropic-ai/sdk";
import { record, replay, wrap, tool, load } from "../src/index.js";

let dir: string;
let srv: http.Server | null = null;
let port = 1;
let hits = 0;

beforeEach(() => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), "crashlab-js-real-"));
  hits = 0;
});
afterEach(async () => {
  if (srv) await stopServer();
  srv = null;
});

function sse(res: http.ServerResponse, events: [string | null, any][], done: boolean) {
  res.writeHead(200, { "content-type": "text/event-stream" });
  for (const [ev, data] of events) res.write((ev ? "event: " + ev + "\n" : "") + "data: " + JSON.stringify(data) + "\n\n");
  if (done) res.write("data: [DONE]\n\n");
  res.end();
}
function json(res: http.ServerResponse, o: any) {
  res.writeHead(200, { "content-type": "application/json" });
  res.end(JSON.stringify(o));
}

async function stopServer() {
  const s = srv!;
  srv = null;
  s.closeAllConnections?.();
  await new Promise((r) => s.close(r));
}

async function startServer() {
  srv = http.createServer((req, res) => {
    let body = "";
    req.on("data", (c) => (body += c));
    req.on("end", () => {
      hits++;
      const b = JSON.parse(body || "{}");
      const url = (req.url || "").split("?")[0];
      if (b.model === "err") {
        res.writeHead(429, { "content-type": "application/json" });
        return res.end(JSON.stringify({ error: { message: "slow down", type: "rate_limit_error" } }));
      }
      const last = (b.messages || [])[(b.messages || []).length - 1] || {};
      const isToolResult = last.role === "tool" || (Array.isArray(last.content) && last.content.some((c: any) => c.type === "tool_result"));
      if (url.endsWith("/chat/completions")) {
        if (!b.stream) {
          if (isToolResult)
            return json(res, { id: "c2", object: "chat.completion", created: 1, model: b.model, choices: [{ index: 0, message: { role: "assistant", content: "It is sunny", refusal: null }, finish_reason: "stop", logprobs: null }], usage: { prompt_tokens: 20, completion_tokens: 4, total_tokens: 24 } });
          return json(res, { id: "c0", object: "chat.completion", created: 1, model: b.model, choices: [{ index: 0, message: { role: "assistant", content: null, refusal: null, tool_calls: [{ id: "call_1", type: "function", function: { name: "get_weather", arguments: '{"city": "Paris"}' } }] }, finish_reason: "tool_calls", logprobs: null }], usage: { prompt_tokens: 10, completion_tokens: 4, total_tokens: 14 } });
        }
        const chunk = (delta: any, finish: any = null) => [null, { id: "c1", object: "chat.completion.chunk", created: 1, model: b.model, choices: [{ index: 0, delta, finish_reason: finish }] }] as [null, any];
        return sse(res, [chunk({ role: "assistant", content: "" }), chunk({ content: "Hel" }), chunk({ content: "lo" }), chunk({}, "stop"), [null, { id: "c1", object: "chat.completion.chunk", created: 1, model: b.model, choices: [], usage: { prompt_tokens: 5, completion_tokens: 2, total_tokens: 7 } }]], true);
      }
      if (url.endsWith("/responses")) {
        const final = { id: "r1", object: "response", created_at: 1, model: b.model, status: "completed", output: [{ id: "m1", type: "message", role: "assistant", status: "completed", content: [{ type: "output_text", text: "Hi there", annotations: [] }] }], usage: { input_tokens: 7, output_tokens: 3, total_tokens: 10 } };
        if (!b.stream) return json(res, final);
        const item = final.output[0];
        return sse(res, [
          ["response.created", { type: "response.created", sequence_number: 0, response: { ...final, status: "in_progress", output: [] } }],
          ["response.output_item.added", { type: "response.output_item.added", sequence_number: 1, output_index: 0, item: { ...item, status: "in_progress", content: [] } }],
          ["response.content_part.added", { type: "response.content_part.added", sequence_number: 2, item_id: "m1", output_index: 0, content_index: 0, part: { type: "output_text", text: "", annotations: [] } }],
          ["response.output_text.delta", { type: "response.output_text.delta", sequence_number: 3, item_id: "m1", output_index: 0, content_index: 0, delta: "Hi ", logprobs: [] }],
          ["response.output_text.delta", { type: "response.output_text.delta", sequence_number: 4, item_id: "m1", output_index: 0, content_index: 0, delta: "there", logprobs: [] }],
          ["response.output_text.done", { type: "response.output_text.done", sequence_number: 5, item_id: "m1", output_index: 0, content_index: 0, text: "Hi there", logprobs: [] }],
          ["response.content_part.done", { type: "response.content_part.done", sequence_number: 6, item_id: "m1", output_index: 0, content_index: 0, part: item.content[0] }],
          ["response.output_item.done", { type: "response.output_item.done", sequence_number: 7, output_index: 0, item }],
          ["response.completed", { type: "response.completed", sequence_number: 8, response: final }],
        ], false);
      }
      if (url.endsWith("/messages")) {
        const usage = { input_tokens: 9, output_tokens: 5, cache_creation_input_tokens: 0, cache_read_input_tokens: 0 };
        if (!b.stream) {
          if (isToolResult) return json(res, { id: "msg_2", type: "message", role: "assistant", model: b.model, content: [{ type: "text", text: "It is sunny" }], stop_reason: "end_turn", stop_sequence: null, usage });
          return json(res, { id: "msg_1", type: "message", role: "assistant", model: b.model, content: [{ type: "tool_use", id: "toolu_1", name: "get_weather", input: { city: "Paris" } }], stop_reason: "tool_use", stop_sequence: null, usage });
        }
        return sse(res, [
          ["message_start", { type: "message_start", message: { id: "msg_3", type: "message", role: "assistant", model: b.model, content: [], stop_reason: null, stop_sequence: null, usage: { ...usage, output_tokens: 1 } } }],
          ["content_block_start", { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } }],
          ["content_block_delta", { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "Hel" } }],
          ["content_block_delta", { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "lo" } }],
          ["content_block_stop", { type: "content_block_stop", index: 0 }],
          ["message_delta", { type: "message_delta", delta: { stop_reason: "end_turn", stop_sequence: null }, usage: { output_tokens: 2 } }],
          ["message_stop", { type: "message_stop" }],
        ], false);
      }
      res.writeHead(404);
      res.end("{}");
    });
  });
  await new Promise<void>((r) => srv!.listen(0, "127.0.0.1", () => r()));
  port = (srv!.address() as any).port;
}

const getWeather = tool(async ({ city }: { city: string }) => ({ city, temp: 21 }), { name: "get_weather" });

async function collect(s: any): Promise<any[]> {
  const out: any[] = [];
  for await (const c of s) out.push(c);
  return out;
}

function clients() {
  const base = "http://127.0.0.1:" + port;
  return {
    oa: wrap(new OpenAI({ apiKey: "dummy", baseURL: base + "/v1", maxRetries: 0 })),
    an: wrap(new Anthropic({ apiKey: "dummy", baseURL: base, maxRetries: 0 })),
  };
}

async function agent() {
  const { oa, an } = clients();
  const out: any = {};
  const messages: any[] = [{ role: "user", content: "weather in Paris?" }];
  const r = await oa.chat.completions.create({ model: "gpt-4o-mini", messages });
  const call = (r.choices[0].message as any).tool_calls[0];
  const w = await getWeather(JSON.parse(call.function.arguments));
  messages.push(r.choices[0].message, { role: "tool", tool_call_id: call.id, content: JSON.stringify(w) });
  const r2 = await oa.chat.completions.create({ model: "gpt-4o-mini", messages });
  out.chat = r2.choices[0].message.content;
  out.chatStream = (await collect(await oa.chat.completions.create({ model: "gpt-4o-mini", messages: [{ role: "user", content: "hi" }], stream: true }))).map((c) => c.choices[0]?.delta?.content ?? "");
  const resp: any = await oa.responses.create({ model: "gpt-4o-mini", input: "hi" });
  out.responses = [resp.output[0].content[0].text, resp.output_text];
  out.responsesStream = (await collect(await oa.responses.create({ model: "gpt-4o-mini", input: "hi", stream: true }))).map((e: any) => e.type + ":" + (e.delta ?? ""));

  const am: any[] = [{ role: "user", content: "weather in Paris?" }];
  const a1 = await an.messages.create({ model: "claude-3-5-haiku-latest", max_tokens: 100, messages: am });
  const tu: any = a1.content[0];
  const w2 = await getWeather(tu.input);
  am.push({ role: "assistant", content: a1.content }, { role: "user", content: [{ type: "tool_result", tool_use_id: tu.id, content: JSON.stringify(w2) }] });
  const a2 = await an.messages.create({ model: "claude-3-5-haiku-latest", max_tokens: 100, messages: am });
  out.anthropic = (a2.content[0] as any).text;
  out.anthropicStream = (await collect(await an.messages.create({ model: "claude-3-5-haiku-latest", max_tokens: 100, messages: [{ role: "user", content: "hi" }], stream: true }))).map((e: any) => e.type + (e.delta?.text ?? ""));

  // SDK helper streams
  const cs: any = (oa.chat.completions as any).stream({ model: "gpt-4o-mini", messages: [{ role: "user", content: "hi" }] });
  out.chatHelper = (await collect(cs)).length;
  out.chatHelperFinal = (await cs.finalChatCompletion()).choices[0].message.content;
  const ms: any = (an.messages as any).stream({ model: "claude-3-5-haiku-latest", max_tokens: 100, messages: [{ role: "user", content: "hi" }] });
  out.anthropicHelperText = await ms.finalText();
  const rs: any = (oa.responses as any).stream({ model: "gpt-4o-mini", input: "hi" });
  out.responsesHelperFinal = (await rs.finalResponse()).output_text;

  try {
    await oa.chat.completions.create({ model: "err", messages: [] });
  } catch (e: any) {
    out.openaiError = [e.constructor.name, e.status];
  }
  try {
    await an.messages.create({ model: "err", max_tokens: 5, messages: [] });
  } catch (e: any) {
    out.anthropicError = [e.constructor.name, e.status];
  }
  return out;
}

describe("real openai and @anthropic-ai/sdk clients", () => {
  it("records through the real clients and strict-replays offline with identical output", async () => {
    await startServer();
    const recorded = await record("real-sdks", agent, { dir });
    expect(hits).toBeGreaterThan(0);
    expect(recorded.chat).toBe("It is sunny");
    expect(recorded.responses).toEqual(["Hi there", "Hi there"]);
    expect(recorded.anthropic).toBe("It is sunny");
    expect(recorded.chatHelperFinal).toBe("Hello");
    expect(recorded.anthropicHelperText).toBe("Hello");
    expect(recorded.responsesHelperFinal).toBe("Hi there");
    await stopServer();
    const before = hits;
    port = 1; // nothing listens here; replay must not touch the network
    const { result } = await replay("last", agent, { dir, checkOutput: true });
    expect(hits).toBe(before);
    expect(result).toEqual(recorded);
    expect(result.openaiError[1]).toBe(429);

    const run = load("last", dir);
    const source = load(run.replay_of!, dir);
    expect(source.status).toBe("ok");
    expect(source.steps.map((s) => s.operation)).toEqual([
      "chat", "execute_tool", "chat", "chat", "chat", "chat",
      "chat", "execute_tool", "chat", "chat",
      "chat", "chat", "chat",
      "chat", "chat",
    ]);
    expect(source.steps[0].response?.tool_calls?.[0]?.arguments ?? source.steps[0].response).toBeTruthy();
    expect(source.steps[13].error?.type).toBe("RateLimitError");
    expect(source.steps[14].error?.type).toBe("RateLimitError");
    expect(source.steps[13].error?.status_code).toBe(429);
  });
});
