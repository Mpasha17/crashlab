/** Assemble streamed responses into the final response shape, and record streams. */

export type Api = "openai.chat.completions" | "openai.responses" | "anthropic.messages";

export class Assembler {
  chunks = 0;
  items: any[] = [];
  add(chunk: any): void {
    this.chunks++;
    this.items.push(chunk);
  }
  result(): any {
    return null;
  }
}

export class OpenAIChatAssembler extends Assembler {
  result(): any {
    if (!this.items.length) return null;
    const out: any = { object: "chat.completion", choices: [] };
    const choices = new Map<number, any>();
    const toolState = new Map<string, any>();
    for (const c of this.items) {
      if (!c || typeof c !== "object") continue;
      for (const k of ["id", "model", "created", "system_fingerprint", "service_tier"]) if (c[k] != null && out[k] == null) out[k] = c[k];
      if (c.usage) out.usage = c.usage;
      for (const ch of c.choices || []) {
        const i = ch.index ?? 0;
        if (!choices.has(i)) choices.set(i, { index: i, message: { role: "assistant", content: null }, finish_reason: null });
        const dst = choices.get(i);
        const d = ch.delta || {};
        if (d.role) dst.message.role = d.role;
        if (typeof d.content === "string") dst.message.content = (dst.message.content ?? "") + d.content;
        if (d.refusal) dst.message.refusal = (dst.message.refusal ?? "") + d.refusal;
        for (const tc of d.tool_calls || []) {
          const key = `${i}:${tc.index ?? 0}`;
          if (!toolState.has(key)) {
            const call = { id: tc.id ?? null, type: "function", function: { name: tc.function?.name ?? "", arguments: "" } };
            toolState.set(key, call);
            (dst.message.tool_calls ??= []).push(call);
          }
          const call = toolState.get(key);
          if (tc.id && !call.id) call.id = tc.id;
          if (tc.function?.name && !call.function.name) call.function.name = tc.function.name;
          if (typeof tc.function?.arguments === "string") call.function.arguments += tc.function.arguments;
        }
        if (ch.finish_reason) dst.finish_reason = ch.finish_reason;
      }
    }
    out.choices = [...choices.values()].sort((a, b) => a.index - b.index);
    return out;
  }
}

export class ResponsesAssembler extends Assembler {
  result(): any {
    let final: any = null;
    for (const e of this.items) {
      if (e && typeof e === "object" && e.response && typeof e.response === "object") final = e.response;
    }
    if (final) return final;
    // no terminal event: rebuild text from deltas
    let text = "";
    for (const e of this.items) if (e?.type === "response.output_text.delta" && typeof e.delta === "string") text += e.delta;
    if (!this.items.length) return null;
    return {
      object: "response",
      status: "completed",
      output: [{ type: "message", role: "assistant", content: [{ type: "output_text", text }] }],
    };
  }
}

export class AnthropicAssembler extends Assembler {
  result(): any {
    if (!this.items.length) return null;
    const msg: any = { type: "message", role: "assistant", content: [] };
    const blocks: any[] = [];
    const jsonBuf = new Map<number, string>();
    for (const e of this.items) {
      if (!e || typeof e !== "object") continue;
      if (e.type === "message_start" && e.message) {
        Object.assign(msg, e.message);
        msg.content = [];
      } else if (e.type === "content_block_start") {
        const b = { ...(e.content_block || {}) };
        blocks[e.index ?? blocks.length] = b;
        if (b.type === "tool_use") jsonBuf.set(e.index ?? 0, "");
      } else if (e.type === "content_block_delta") {
        const i = e.index ?? 0;
        const b = (blocks[i] ??= { type: "text", text: "" });
        const d = e.delta || {};
        if (d.type === "text_delta") b.text = (b.text ?? "") + (d.text ?? "");
        else if (d.type === "input_json_delta") jsonBuf.set(i, (jsonBuf.get(i) ?? "") + (d.partial_json ?? ""));
        else if (d.type === "thinking_delta") b.thinking = (b.thinking ?? "") + (d.thinking ?? "");
      } else if (e.type === "content_block_stop") {
        const i = e.index ?? 0;
        if (jsonBuf.has(i)) {
          const s = jsonBuf.get(i)!;
          if (s) {
            try {
              blocks[i].input = JSON.parse(s);
            } catch {
              blocks[i].input = s;
            }
          }
        }
      } else if (e.type === "message_delta") {
        if (e.delta?.stop_reason) msg.stop_reason = e.delta.stop_reason;
        if (e.usage) msg.usage = { ...(msg.usage || {}), ...e.usage };
      }
    }
    msg.content = blocks.filter((b) => b !== undefined);
    return msg;
  }
}

export function newAssembler(api: Api): Assembler {
  if (api === "openai.chat.completions") return new OpenAIChatAssembler();
  if (api === "openai.responses") return new ResponsesAssembler();
  return new AnthropicAssembler();
}

/** Minimal stream chunks that replay a recorded (assembled) response. */
export function synthesizeChunks(api: Api, raw: any): any[] {
  raw = raw || {};
  if (api === "openai.chat.completions") {
    const chunks: any[] = [];
    const base = { id: raw.id ?? null, object: "chat.completion.chunk", model: raw.model ?? null };
    const choices = raw.choices?.length ? raw.choices : [{ index: 0, message: { role: "assistant", content: "" } }];
    choices.forEach((ch: any, n: number) => {
      const m = ch.message || {};
      const delta: any = { role: m.role || "assistant" };
      if (m.content != null) delta.content = m.content;
      if (m.refusal) delta.refusal = m.refusal;
      if (m.tool_calls?.length)
        delta.tool_calls = m.tool_calls.map((tc: any, i: number) => ({
          index: i,
          id: tc.id,
          type: "function",
          function: { name: tc.function?.name, arguments: tc.function?.arguments ?? "" },
        }));
      chunks.push({ ...base, choices: [{ index: ch.index ?? n, delta, finish_reason: null }] });
      chunks.push({ ...base, choices: [{ index: ch.index ?? n, delta: {}, finish_reason: ch.finish_reason ?? null }] });
    });
    if (raw.usage) chunks.push({ ...base, choices: [], usage: raw.usage });
    return chunks;
  }
  if (api === "openai.responses") {
    const events: any[] = [{ type: "response.created", response: { ...raw, status: "in_progress", output: [] } }];
    for (const item of raw.output || []) {
      if (item?.type === "message")
        for (const part of item.content || [])
          if (part?.type === "output_text") events.push({ type: "response.output_text.delta", delta: part.text });
    }
    events.push({ type: raw.status === "incomplete" ? "response.incomplete" : "response.completed", response: raw });
    return events;
  }
  // anthropic
  const events: any[] = [{ type: "message_start", message: { ...raw, content: [], stop_reason: null } }];
  (raw.content || []).forEach((b: any, index: number) => {
    if (b.type === "text") {
      events.push({ type: "content_block_start", index, content_block: { type: "text", text: "" } });
      events.push({ type: "content_block_delta", index, delta: { type: "text_delta", text: b.text } });
    } else if (b.type === "tool_use") {
      events.push({ type: "content_block_start", index, content_block: { ...b, input: {} } });
      events.push({ type: "content_block_delta", index, delta: { type: "input_json_delta", partial_json: JSON.stringify(b.input ?? {}) } });
    } else {
      events.push({ type: "content_block_start", index, content_block: b });
    }
    events.push({ type: "content_block_stop", index });
  });
  events.push({
    type: "message_delta",
    delta: { stop_reason: raw.stop_reason ?? null },
    usage: { output_tokens: raw.usage?.output_tokens ?? null },
  });
  events.push({ type: "message_stop" });
  return events;
}

function isAsyncIterable(v: any): boolean {
  return v != null && typeof v[Symbol.asyncIterator] === "function";
}
function isSyncIterable(v: any): boolean {
  return v != null && typeof v[Symbol.iterator] === "function" && typeof v !== "string";
}

/** Wrap a live stream: pass chunks through, record the assembled response at the end. */
export function recordingStream(stream: any, asm: Assembler, onDone: (asm: Assembler, error: any, complete: boolean) => void): any {
  let finished = false;
  const done = (error: any, complete: boolean) => {
    if (finished) return;
    finished = true;
    onDone(asm, error, complete);
  };
  const wrapIterator = (it: any, async: boolean) => {
    const proxy: any = {
      next: async (...a: any[]) => {
        try {
          const r = await it.next(...a);
          if (r.done) done(null, true);
          else asm.add(plain(r.value));
          return r;
        } catch (e) {
          done(e, false);
          throw e;
        }
      },
      return: async (v: any) => {
        done(null, false);
        return it.return ? it.return(v) : { done: true, value: v };
      },
      throw: async (e: any) => {
        done(e, false);
        if (it.throw) return it.throw(e);
        throw e;
      },
    };
    if (async) proxy[Symbol.asyncIterator] = () => proxy;
    else {
      proxy[Symbol.iterator] = () => proxy;
      proxy[Symbol.asyncIterator] = () => proxy;
      const nextAsync = proxy.next;
      proxy.next = (...a: any[]) => {
        const r = it.next(...a);
        if (r && typeof r.then === "function") return nextAsync(...a);
        try {
          if (r.done) done(null, true);
          else asm.add(plain(r.value));
          return r;
        } catch (e) {
          done(e, false);
          throw e;
        }
      };
    }
    return proxy;
  };
  if (typeof stream !== "object" || stream === null) return stream;
  return new Proxy(stream, {
    get(target, prop, recv) {
      if (prop === Symbol.asyncIterator && isAsyncIterable(target)) {
        return () => wrapIterator(target[Symbol.asyncIterator](), true);
      }
      if (prop === Symbol.iterator && isSyncIterable(target)) {
        return () => wrapIterator(target[Symbol.iterator](), false);
      }
      if (prop === Symbol.asyncIterator && isSyncIterable(target)) {
        return () => wrapIterator(target[Symbol.iterator](), false);
      }
      const v = Reflect.get(target, prop, target);
      return typeof v === "function" ? v.bind(target) : v;
    },
  });
}

function plain(v: any): any {
  if (v && typeof v === "object" && typeof v.toJSON === "function") {
    try {
      return v.toJSON();
    } catch {
      /* */
    }
  }
  return v;
}

/** A replayed stream over fixed chunks; async and sync iterable, no network. */
export function replayStream(chunks: any[], error?: any): any {
  const make = () => {
    let i = 0;
    const it: any = {
      next: async () => {
        if (i < chunks.length) return { done: false, value: chunks[i++] };
        if (error) throw error;
        return { done: true, value: undefined };
      },
      return: async (v: any) => ({ done: true, value: v }),
      throw: async (e: any) => {
        throw e;
      },
    };
    it[Symbol.asyncIterator] = () => it;
    it[Symbol.iterator] = () => it;
    return it;
  };
  const self: any = {
    [Symbol.asyncIterator]: () => make(),
    [Symbol.iterator]: () => make(),
    controller: { abort() {} },
    abort() {},
    tee() {
      return [replayStream(chunks, error), replayStream(chunks, error)];
    },
    toReadableStream() {
      throw new Error("crashlab: toReadableStream() is not supported on a replayed stream");
    },
  };
  return self;
}
