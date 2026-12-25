/** Request / response normalization to crashlab's common shape (capture/normalize.py). */
import { createHash } from "node:crypto";
import { toJsonable } from "./json.js";

const TRANSPORT_KWARGS = new Set([
  "extra_headers", "extra_query", "timeout", "stream", "stream_options",
  "api_key", "api_base", "base_url", "api_version", "organization",
  "custom_llm_provider", "num_retries", "max_retries", "mock_response", "mock_tool_calls",
  "logger_fn", "metadata",
]);

const DATA_URL = /^data:(?<mt>[\w.+-]+\/[\w.+-]+)?(?:;[^,]*)?;base64,(?<data>.*)$/s;

function dropNone(d: Record<string, any>): Record<string, any> {
  const out: Record<string, any> = {};
  for (const [k, v] of Object.entries(d)) if (v !== null && v !== undefined) out[k] = v;
  return out;
}

export function binaryPlaceholder(data: string, mediaType?: string | null): string {
  let size = Buffer.byteLength(data);
  try {
    size = Buffer.from(data, "base64").length;
  } catch {
    /* keep */
  }
  const digest = createHash("sha256").update(Buffer.from(data, "ascii")).digest("hex").slice(0, 16);
  return `<${mediaType || "binary"} ${size} bytes sha256:${digest}>`;
}

export function parseArguments(args: any): any {
  if (args === null || args === undefined) return {};
  if (typeof args === "string") {
    if (!args.trim()) return {};
    try {
      return JSON.parse(args);
    } catch {
      return args;
    }
  }
  return toJsonable(args);
}

function imageFromUrl(url: any, detail?: any): Record<string, any> {
  if (typeof url === "string" && url.startsWith("data:")) {
    const m = DATA_URL.exec(url);
    const mt = m?.groups?.mt ?? null;
    const data = m ? m.groups!.data : url;
    return dropNone({
      type: "image",
      source: "base64",
      media_type: mt,
      placeholder: binaryPlaceholder(data, mt || "image"),
      detail,
    });
  }
  return dropNone({ type: "image", source: "url", url, detail });
}

export function toolCallPart(id: any, name: any, args: any): Record<string, any> {
  return { type: "tool_call", id: id ?? null, name: name ?? null, arguments: parseArguments(args) };
}

function toolResponseValue(content: any): any {
  content = toJsonable(content);
  if (content === null || content === undefined) return "";
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return content;
  const parts = contentParts(content);
  if (parts.every((p) => p.type === "text")) return parts.map((p) => p.content).join("");
  return parts;
}

export function toolResultPart(id: any, content: any, isError?: any): Record<string, any> {
  const part: Record<string, any> = { type: "tool_call_response", id: id ?? null, response: toolResponseValue(content) };
  if (isError) part.is_error = true;
  return part;
}

export function normalizePart(block: any): Record<string, any> | null {
  block = toJsonable(block);
  if (typeof block === "string") return block ? { type: "text", content: block } : null;
  if (!block || typeof block !== "object" || Array.isArray(block)) return { type: "unknown", data: block };
  const t = block.type;
  if (t === "text" || t === "input_text" || t === "output_text") {
    const text = block.text ?? block.content;
    return text ? { type: "text", content: text } : null;
  }
  if (t === "refusal") return { type: "refusal", content: block.refusal ?? block.content };
  if (t === "image_url") {
    const img = block.image_url && typeof block.image_url === "object" ? block.image_url : { url: block.image_url };
    return imageFromUrl(img.url, img.detail);
  }
  if (t === "input_image") {
    if (block.image_url) return imageFromUrl(block.image_url, block.detail);
    return dropNone({ type: "image", source: "file", file_id: block.file_id });
  }
  if (t === "image") {
    const src = block.source || {};
    if (src.type === "base64") {
      const mt = src.media_type;
      return dropNone({
        type: "image",
        source: "base64",
        media_type: mt,
        placeholder: binaryPlaceholder(src.data || "", mt || "image"),
      });
    }
    if (src.type === "url") return { type: "image", source: "url", url: src.url };
    return dropNone({ type: "image", source: src.type, file_id: src.file_id });
  }
  if (t === "input_audio") {
    const audio = block.input_audio || {};
    return dropNone({
      type: "audio",
      format: audio.format,
      placeholder: binaryPlaceholder(audio.data || "", `audio/${audio.format || "?"}`),
    });
  }
  if (t === "file" || t === "input_file" || t === "document") {
    const inner = block.file && typeof block.file === "object" ? block.file : block;
    const src = inner.source && typeof inner.source === "object" ? inner.source : {};
    return dropNone({
      type: "file",
      filename: inner.filename ?? block.title,
      file_id: inner.file_id,
      url: inner.file_url ?? src.url,
      media_type: src.media_type,
    });
  }
  if (t === "thinking") return { type: "reasoning", content: block.thinking };
  if (t === "redacted_thinking") return { type: "reasoning", content: "[redacted_thinking]" };
  if (t === "tool_use" || t === "server_tool_use") {
    const part = toolCallPart(block.id, block.name, block.input);
    if (t === "server_tool_use") part.server = true;
    return part;
  }
  if (t === "tool_result") return toolResultPart(block.tool_use_id, block.content, block.is_error);
  const data: Record<string, any> = {};
  for (const [k, v] of Object.entries(block)) if (k !== "type" && k !== "cache_control") data[k] = v;
  return { type: t || "unknown", data };
}

export function contentParts(content: any): Record<string, any>[] {
  content = toJsonable(content);
  if (content === null || content === undefined) return [];
  if (typeof content === "string") return content ? [{ type: "text", content }] : [];
  if (!Array.isArray(content)) content = [content];
  return content.map(normalizePart).filter((p: any) => p !== null);
}

function message(role: string, parts: any[], name?: any): Record<string, any> {
  const m: Record<string, any> = { role, parts };
  if (name) m.name = name;
  return m;
}

export function normalizeMessages(messages: any): Record<string, any>[] {
  if (messages === null || messages === undefined) return [];
  if (typeof messages === "string") return [message("user", contentParts(messages))];
  const out: Record<string, any>[] = [];
  for (const raw of messages) {
    const m = toJsonable(raw);
    if (!m || typeof m !== "object" || Array.isArray(m)) {
      out.push(message("user", contentParts(m)));
      continue;
    }
    const itemType = m.type;
    let role = m.role;
    const appendAssistant = (part: any) => {
      if (out.length && out[out.length - 1].role === "assistant") out[out.length - 1].parts.push(part);
      else out.push(message("assistant", [part]));
    };
    if (itemType === "function_call") {
      appendAssistant(toolCallPart(m.call_id ?? m.id, m.name, m.arguments));
      continue;
    }
    if (itemType === "function_call_output") {
      out.push(message("tool", [toolResultPart(m.call_id, m.output)]));
      continue;
    }
    if (itemType === "reasoning") {
      const summary = (m.summary || []).filter((s: any) => s && typeof s === "object").map((s: any) => s.text ?? "").join("");
      appendAssistant({ type: "reasoning", content: summary });
      continue;
    }
    if (role === "tool") {
      out.push(message("tool", [toolResultPart(m.tool_call_id, m.content)]));
      continue;
    }
    if (role === "function") {
      out.push(message("tool", [toolResultPart(m.name, m.content)], m.name));
      continue;
    }
    role = role === "developer" ? "system" : role || "user";
    const content = m.content;
    const blocks = Array.isArray(content) ? content : null;
    let parts: any[] = [];
    const toolResults: any[] = [];
    if (blocks !== null) {
      for (const b of blocks) {
        const p = normalizePart(b);
        if (p === null) continue;
        (p.type === "tool_call_response" ? toolResults : parts).push(p);
      }
    } else {
      parts = contentParts(content);
    }
    if (role === "assistant") {
      const reasoning = m.reasoning_content || m.reasoning;
      if (typeof reasoning === "string" && reasoning) parts.unshift({ type: "reasoning", content: reasoning });
    }
    for (const tc of m.tool_calls || []) {
      const fn = tc.function || {};
      parts.push(toolCallPart(tc.id, fn.name, fn.arguments));
    }
    if (m.function_call) parts.push(toolCallPart(null, m.function_call.name, m.function_call.arguments));
    if (m.refusal) parts.push({ type: "refusal", content: m.refusal });
    for (const tr of toolResults) out.push(message("tool", [tr]));
    if (parts.length || !toolResults.length) out.push(message(role, parts, m.name));
  }
  return out;
}

export function systemText(system: any): string | null {
  if (system === null || system === undefined) return null;
  const texts = contentParts(system).filter((p) => p.type === "text").map((p) => p.content);
  return texts.length ? texts.join("\n\n") : null;
}

export function splitLeadingSystem(messages: Record<string, any>[]): [string | null, Record<string, any>[]] {
  const texts: string[] = [];
  let i = 0;
  while (i < messages.length && messages[i].role === "system") {
    texts.push(...messages[i].parts.filter((p: any) => p.type === "text").map((p: any) => p.content));
    i++;
  }
  return [texts.length ? texts.join("\n\n") : null, messages.slice(i)];
}

export function normalizeTools(tools: any): Record<string, any>[] {
  const out: Record<string, any>[] = [];
  for (const raw of toJsonable(tools) || []) {
    if (!raw || typeof raw !== "object") continue;
    const t = raw.type;
    if (t === "function" && raw.function && typeof raw.function === "object") {
      const fn = raw.function;
      out.push(dropNone({ type: "function", name: fn.name, description: fn.description, parameters: fn.parameters, strict: fn.strict }));
    } else if (t === "function" || ("input_schema" in raw && (t === undefined || t === null || t === "custom"))) {
      out.push(
        dropNone({
          type: "function",
          name: raw.name,
          description: raw.description,
          parameters: raw.parameters ?? raw.input_schema,
          strict: raw.strict,
        }),
      );
    } else {
      const config: Record<string, any> = {};
      for (const [k, v] of Object.entries(raw)) if (k !== "type" && k !== "name" && k !== "cache_control") config[k] = v;
      out.push(dropNone({ type: t, name: raw.name, config: Object.keys(config).length ? config : null }));
    }
  }
  return out;
}

export function normalizeToolChoice(choice: any): any {
  choice = toJsonable(choice);
  if (choice === null || choice === undefined) return null;
  if (typeof choice === "string") return { type: choice === "any" ? "required" : choice };
  if (typeof choice === "object") {
    const t = choice.type;
    if (t === "function") return { type: "tool", name: choice.function?.name ?? choice.name };
    if (t === "tool") return { type: "tool", name: choice.name };
    if (["auto", "none", "any", "required"].includes(t)) return { type: t === "any" ? "required" : t };
  }
  return choice;
}

export function normalizeParams(data: Record<string, any>, renames: Record<string, string> = {}): Record<string, any> {
  const params: Record<string, any> = {};
  for (const [k, v] of Object.entries(data)) {
    if (TRANSPORT_KWARGS.has(k) || v === null || v === undefined) continue;
    params[renames[k] ?? k] = v;
  }
  if (typeof params.stop === "string") params.stop = [params.stop];
  if ("tool_choice" in params) {
    const tc = toJsonable(params.tool_choice);
    if (tc && typeof tc === "object" && tc.disable_parallel_tool_use !== undefined && tc.disable_parallel_tool_use !== null)
      params.parallel_tool_calls ??= !tc.disable_parallel_tool_use;
    params.tool_choice = normalizeToolChoice(tc);
  }
  return params;
}

function kwargsJsonable(kwargs: Record<string, any>): Record<string, any> {
  const out: Record<string, any> = {};
  for (const [k, v] of Object.entries(kwargs || {})) if (v !== null && v !== undefined) out[k] = toJsonable(v);
  return out;
}

export function normalizeOpenaiChatRequest(kwargs: Record<string, any>): Record<string, any> {
  const data = kwargsJsonable(kwargs);
  let messages = normalizeMessages(data.messages || []);
  delete data.messages;
  let tools = normalizeTools(data.tools || []);
  delete data.tools;
  if ("functions" in data) {
    tools = tools.concat(normalizeTools(data.functions.map((f: any) => ({ type: "function", function: f }))));
    delete data.functions;
  }
  const [system, rest] = splitLeadingSystem(messages);
  messages = rest;
  return { system, messages, tools, params: normalizeParams(data) };
}

export function normalizeAnthropicRequest(kwargs: Record<string, any>): Record<string, any> {
  const data = kwargsJsonable(kwargs);
  const system = systemText(data.system);
  delete data.system;
  const messages = normalizeMessages(data.messages || []);
  delete data.messages;
  const tools = normalizeTools(data.tools || []);
  delete data.tools;
  return { system, messages, tools, params: normalizeParams(data, { stop_sequences: "stop" }) };
}

export function normalizeOpenaiResponsesRequest(kwargs: Record<string, any>): Record<string, any> {
  const data = kwargsJsonable(kwargs);
  let messages = normalizeMessages(data.input);
  delete data.input;
  const instructions = systemText(data.instructions);
  delete data.instructions;
  const [lead, rest] = splitLeadingSystem(messages);
  messages = rest;
  const system = [instructions, lead].filter((s) => s).join("\n\n") || null;
  const tools = normalizeTools(data.tools || []);
  delete data.tools;
  return { system, messages, tools, params: normalizeParams(data, { max_output_tokens: "max_tokens" }) };
}

function usage(inp: any, out: any, total?: any, extra: Record<string, any> = {}): Record<string, any> {
  const u: Record<string, any> = {
    input_tokens: inp ?? null,
    output_tokens: out ?? null,
    total_tokens: total ?? (inp != null || out != null ? (inp || 0) + (out || 0) : null),
  };
  for (const [k, v] of Object.entries(extra)) if (v) u[k] = v;
  return u;
}

function toolCallsFromParts(parts: any[]): any[] {
  return parts
    .filter((p) => p.type === "tool_call")
    .map((p) => ({ id: p.id, type: "function", name: p.name, arguments: p.arguments }));
}

const OPENAI_FINISH: Record<string, string> = { function_call: "tool_calls" };
const ANTHROPIC_FINISH: Record<string, string> = {
  end_turn: "stop",
  stop_sequence: "stop",
  tool_use: "tool_calls",
  max_tokens: "length",
  model_context_window_exceeded: "length",
  refusal: "content_filter",
  pause_turn: "pause",
};

export function normalizeOpenaiChatResponse(resp: any): [Record<string, any>, Record<string, any>] {
  const raw = toJsonable(resp) ?? {};
  const messages: any[] = [];
  let toolCalls: any[] = [];
  const providerReasons: any[] = [];
  for (const choice of raw.choices || []) {
    const msg = { ...(choice.message || {}) };
    msg.role = msg.role || "assistant";
    delete msg.tool_call_id;
    const norm = normalizeMessages([msg]);
    const m = norm.length ? norm[0] : message("assistant", []);
    messages.push(m);
    providerReasons.push(choice.finish_reason ?? null);
    if (!toolCalls.length) toolCalls = toolCallsFromParts(m.parts);
  }
  const u = raw.usage || {};
  const us = usage(u.prompt_tokens ?? u.input_tokens, u.completion_tokens ?? u.output_tokens, u.total_tokens, {
    cache_read_input_tokens: (u.prompt_tokens_details || {}).cached_tokens,
    reasoning_tokens: (u.completion_tokens_details || {}).reasoning_tokens,
  });
  const reasons = providerReasons.map((r, i) => {
    if (r === "stop" && messages[i].parts.some((p: any) => p.type === "tool_call")) return "tool_calls";
    return r == null ? r : OPENAI_FINISH[r] ?? r;
  });
  return [
    {
      messages,
      tool_calls: toolCalls,
      finish_reason: reasons.length ? reasons[0] : null,
      finish_reasons: reasons,
      provider_finish_reason: providerReasons.length ? providerReasons[0] : null,
      model: raw.model ?? null,
      id: raw.id ?? null,
      usage: us,
    },
    raw,
  ];
}

export function normalizeAnthropicResponse(resp: any): [Record<string, any>, Record<string, any>] {
  const raw = toJsonable(resp) ?? {};
  const parts = contentParts(raw.content || []);
  const stop = raw.stop_reason ?? null;
  const reason = stop ? ANTHROPIC_FINISH[stop] ?? stop : null;
  const u = raw.usage || {};
  const cacheRead = u.cache_read_input_tokens || 0;
  const cacheWrite = u.cache_creation_input_tokens || 0;
  const inp = u.input_tokens;
  const us = usage(inp != null ? inp + cacheRead + cacheWrite : null, u.output_tokens, undefined, {
    cache_read_input_tokens: cacheRead,
    cache_creation_input_tokens: cacheWrite,
  });
  return [
    {
      messages: [message("assistant", parts)],
      tool_calls: toolCallsFromParts(parts),
      finish_reason: reason,
      finish_reasons: reason ? [reason] : [],
      provider_finish_reason: stop,
      model: raw.model ?? null,
      id: raw.id ?? null,
      usage: us,
    },
    raw,
  ];
}

export function normalizeOpenaiResponsesResponse(resp: any): [Record<string, any>, Record<string, any>] {
  const raw = toJsonable(resp) ?? {};
  const parts: any[] = [];
  for (const item of raw.output || []) {
    if (!item || typeof item !== "object") continue;
    const t = item.type;
    if (t === "message") parts.push(...contentParts(item.content || []));
    else if (t === "function_call") parts.push(toolCallPart(item.call_id, item.name, item.arguments));
    else if (t === "reasoning") {
      const summary = (item.summary || []).map((s: any) => s?.text ?? "").join("");
      if (summary) parts.push({ type: "reasoning", content: summary });
    } else {
      const data: Record<string, any> = {};
      for (const [k, v] of Object.entries(item)) if (k !== "type") data[k] = v;
      parts.push({ type: t || "unknown", data });
    }
  }
  const toolCalls = toolCallsFromParts(parts);
  const status = raw.status ?? null;
  const incomplete = (raw.incomplete_details || {}).reason ?? null;
  let reason: any;
  if (status === "incomplete") reason = incomplete === "max_output_tokens" ? "length" : incomplete || "incomplete";
  else if (status === "failed") reason = "error";
  else if (toolCalls.length) reason = "tool_calls";
  else if (status === "completed" || status === null) reason = "stop";
  else reason = status;
  const u = raw.usage || {};
  const us = usage(u.input_tokens, u.output_tokens, u.total_tokens, {
    cache_read_input_tokens: (u.input_tokens_details || {}).cached_tokens,
    reasoning_tokens: (u.output_tokens_details || {}).reasoning_tokens,
  });
  return [
    {
      messages: [message("assistant", parts)],
      tool_calls: toolCalls,
      finish_reason: reason,
      finish_reasons: reason ? [reason] : [],
      provider_finish_reason: incomplete || status,
      model: raw.model ?? null,
      id: raw.id ?? null,
      usage: us,
    },
    raw,
  ];
}

// --- prompt id (prompts.py) ------------------------------------------------------------

const PLACEHOLDERS = [
  /\{\{[^{}\n]{0,80}\}\}/g,
  /\$\{[^{}\n]{0,80}\}/g,
  /\{%[^{}\n]{0,80}%\}/g,
  /%\([A-Za-z_][\w.]{0,40}\)[sdif]/g,
  /\{[A-Za-z_][\w.\[\]'"]{0,40}(?:![rsa])?(?::[^{}\n]{0,20})?\}/g,
  /\{\s*\d{0,3}\s*\}/g,
];
const UUID = /\b[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b/g;
const DATE = /\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?/g;

export function promptId(text: any): string | null {
  if (text === null || text === undefined || !String(text).trim()) return null;
  let out = String(text);
  out = out.replace(UUID, "{uuid}").replace(DATE, "{date}");
  for (const p of PLACEHOLDERS) out = out.replace(p, "{}");
  out = out.replace(/\s+/g, " ").trim();
  return "p-" + createHash("sha256").update(out, "utf8").digest("hex").slice(0, 6);
}
