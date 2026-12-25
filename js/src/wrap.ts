/** Record / replay wrappers for the official `openai` and `@anthropic-ai/sdk` clients. */
import { current } from "./context.js";
import { toJsonable } from "./json.js";
import type { StepDict } from "./store.js";
import {
  beginStep,
  failStep,
  finishFrom,
  finishStep,
  replaySource,
  type PendingStep,
} from "./run.js";
import * as N from "./normalize.js";
import { newAssembler, recordingStream, replayStream, synthesizeChunks, type Api } from "./streams.js";

export interface WrapOptions {
  /** Label steps with ``gen_ai.agent.name``. */
  agent?: string;
  /** Force the provider when auto-detection is ambiguous. */
  provider?: "openai" | "anthropic";
}

interface Adapter {
  provider: string;
  api: Api;
  normalizeRequest: (kw: Record<string, any>) => Record<string, any>;
  normalizeResponse: (resp: any) => [Record<string, any>, Record<string, any>];
}

const CHAT: Adapter = {
  provider: "openai",
  api: "openai.chat.completions",
  normalizeRequest: N.normalizeOpenaiChatRequest,
  normalizeResponse: N.normalizeOpenaiChatResponse,
};
const RESPONSES: Adapter = {
  provider: "openai",
  api: "openai.responses",
  normalizeRequest: N.normalizeOpenaiResponsesRequest,
  normalizeResponse: N.normalizeOpenaiResponsesResponse,
};
const ANTHROPIC: Adapter = {
  provider: "anthropic",
  api: "anthropic.messages",
  normalizeRequest: N.normalizeAnthropicRequest,
  normalizeResponse: N.normalizeAnthropicResponse,
};

const PARAM_ATTRS: [string, string][] = [
  ["temperature", "gen_ai.request.temperature"],
  ["top_p", "gen_ai.request.top_p"],
  ["top_k", "gen_ai.request.top_k"],
  ["max_tokens", "gen_ai.request.max_tokens"],
  ["seed", "gen_ai.request.seed"],
  ["frequency_penalty", "gen_ai.request.frequency_penalty"],
  ["presence_penalty", "gen_ai.request.presence_penalty"],
];

function requestAttributes(a: Adapter, normalized: any, stream: boolean, agent?: string): Record<string, any> {
  const params = normalized.params || {};
  const attrs: Record<string, any> = { "gen_ai.provider.name": a.provider, "crashlab.api": a.api };
  if (agent) attrs["gen_ai.agent.name"] = agent;
  if (typeof params.model === "string") attrs["gen_ai.request.model"] = params.model;
  for (const [k, attr] of PARAM_ATTRS) if (typeof params[k] === "number") attrs[attr] = params[k];
  if (params.stop) attrs["gen_ai.request.stop_sequences"] = params.stop;
  if (stream) attrs["crashlab.stream"] = true;
  return attrs;
}

function responseAttributes(norm: any): Record<string, any> {
  const u = norm.usage || {};
  const attrs: Record<string, any> = {
    "gen_ai.response.model": norm.model,
    "gen_ai.response.id": norm.id,
    "gen_ai.response.finish_reasons": norm.finish_reasons || [],
    "gen_ai.usage.input_tokens": u.input_tokens,
    "gen_ai.usage.output_tokens": u.output_tokens,
    "gen_ai.usage.cache_read.input_tokens": u.cache_read_input_tokens,
    "gen_ai.usage.cache_creation.input_tokens": u.cache_creation_input_tokens,
    "gen_ai.usage.reasoning.output_tokens": u.reasoning_tokens,
    "crashlab.usage.total_tokens": u.total_tokens,
  };
  return Object.fromEntries(Object.entries(attrs).filter(([, v]) => v !== null && v !== undefined));
}

function recordedError(src: StepDict): Error {
  const e: any = new Error(src.error?.message ?? "recorded error");
  e.name = src.error?.type || "Error";
  if (src.error?.status_code != null) e.status = src.error.status_code;
  if (src.error?.body != null) e.error = src.error.body;
  e.crashlabRecorded = true;
  return e;
}

function serveReplay(p: PendingStep, src: StepDict, adapter: Adapter, stream: boolean): any {
  finishFrom(p, src);
  const err = src.error ? recordedError(src) : null;
  if (stream) {
    const stored = src.attributes?.["crashlab.js.stream.chunks"];
    const chunks = Array.isArray(stored) ? stored : synthesizeChunks(adapter.api, src.raw_response);
    if (err && !chunks.length) throw err;
    return replayStream(chunks, err);
  }
  if (err) throw err;
  return toJsonable(src.raw_response ?? {});
}

function wrapCreate(target: any, fn: Function, adapter: Adapter, opts: WrapOptions): Function {
  return function (this: any, body: any = {}, ...rest: any[]) {
    const ctx = current();
    if (!ctx) return fn.call(target, body, ...rest);
    const kwargs: Record<string, any> = body && typeof body === "object" ? { ...body } : {};
    const stream = kwargs.stream === true;
    const normalized = adapter.normalizeRequest(kwargs);
    const model = normalized.params?.model;
    const p = beginStep("chat", typeof model === "string" ? model : "unknown-model", normalized, {
      attributes: requestAttributes(adapter, normalized, stream, opts.agent),
      rawRequest: toJsonable(kwargs),
    })!;
    const src = replaySource(p);
    if (src) return Promise.resolve().then(() => serveReplay(p, src, adapter, stream));

    let result: any;
    try {
      result = fn.call(target, body, ...rest);
    } catch (e) {
      failStep(p, e);
      throw e;
    }
    return Promise.resolve(result).then(
      (resp) => {
        if (stream) {
          const asm = newAssembler(adapter.api);
          return recordingStream(resp, asm, (a, error, complete) => {
            const raw = a.result();
            let norm: any = null;
            let rawNorm: any = null;
            if (raw) [norm, rawNorm] = adapter.normalizeResponse(raw);
            const attrs = norm ? responseAttributes(norm) : {};
            attrs["crashlab.stream.chunks"] = a.chunks;
            attrs["crashlab.stream.complete"] = Boolean(complete && !error);
            attrs["crashlab.js.stream.chunks"] = toJsonable(a.items);
            if (error) failStep(p, error, { response: norm, rawResponse: rawNorm, attributes: attrs });
            else finishStep(p, norm, { rawResponse: rawNorm, attributes: attrs });
          });
        }
        const plain = toJsonable(resp);
        const [norm, raw] = adapter.normalizeResponse(plain);
        const attrs = responseAttributes(norm);
        attrs["crashlab.response.type"] = "js." + (resp?.constructor?.name ?? typeof resp);
        finishStep(p, norm, { rawResponse: raw, attributes: attrs });
        return resp;
      },
      (e) => {
        failStep(p, e);
        throw e;
      },
    );
  };
}

const proxyCache = new WeakMap<object, any>();

function wrapResource(obj: any, path: string[], opts: WrapOptions, adapterFor: (path: string[]) => Adapter | null): any {
  if (proxyCache.has(obj)) return proxyCache.get(obj);
  const proxy = new Proxy(obj, {
    get(target, prop) {
      const v = Reflect.get(target, prop, target);
      if (typeof prop !== "string") return v;
      const here = [...path, prop];
      const key = here.join(".");
      if (typeof v === "function" && (key === "chat.completions.create" || key === "responses.create" || key === "messages.create")) {
        const adapter = adapterFor(here)!;
        return wrapCreate(target, v, adapter, opts);
      }
      if (v && typeof v === "object" && ["chat", "chat.completions", "responses", "messages"].includes(key)) {
        return wrapResource(v, here, opts, adapterFor);
      }
      return typeof v === "function" ? v.bind(target) : v;
    },
  });
  proxyCache.set(obj, proxy);
  return proxy;
}

/**
 * Wrap an OpenAI (`chat.completions.create`, `responses.create`) or Anthropic
 * (`messages.create`) client, streaming included. Outside a `record()` / `replay()`
 * the client behaves exactly as before. Returns a proxy; the client is not modified.
 */
export function wrap<T extends object>(client: T, options: WrapOptions = {}): T {
  const c = client as any;
  const isAnthropic =
    options.provider === "anthropic" ||
    (options.provider !== "openai" && c && c.messages && typeof c.messages.create === "function" && !c.chat);
  const adapterFor = (path: string[]): Adapter | null => {
    const key = path.join(".");
    if (key === "messages.create") return ANTHROPIC;
    if (key === "responses.create") return RESPONSES;
    if (key === "chat.completions.create") return CHAT;
    return null;
  };
  void isAnthropic;
  return wrapResource(c, [], options, adapterFor);
}
