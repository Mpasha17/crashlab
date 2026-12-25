import { performance } from "node:perf_hooks";
import { storage, spanStorage, current, currentSpanId } from "./context.js";
import { newSpanId, newUlid, utcNow } from "./ids.js";
import { requestHash, toJsonable, deepClone } from "./json.js";
import { getRedactor } from "./redact.js";
import { promptId } from "./normalize.js";
import { Store, type RunDict, type StepDict } from "./store.js";

export const VERSION = "0.0.8";

export interface ErrorInfo {
  type: string;
  message: string;
  is_tool_error: boolean;
  status_code: number | null;
  traceback: string | null;
  body: any;
}

export function errorInfo(exc: any, isToolError = false): ErrorInfo {
  const status = exc?.status ?? exc?.status_code ?? exc?.response?.status;
  let body = exc?.error ?? exc?.body ?? null;
  if (body !== null && body !== undefined) {
    body = toJsonable(body);
    if (JSON.stringify(body).length > 4000) body = JSON.stringify(body).slice(0, 4000);
  } else body = null;
  let name = exc instanceof Error ? exc.name || exc.constructor?.name : typeof exc;
  // The openai npm client leaves `name` as "Error" on its API errors; use the class name instead.
  const ctor = exc?.constructor?.name;
  if (exc instanceof Error && (!name || name === "Error") && typeof ctor === "string" && ctor && ctor !== "Error") name = ctor;
  const message = exc instanceof Error ? exc.message : String(exc);
  const stack = exc instanceof Error && exc.stack ? String(exc.stack).slice(-8000) : null;
  return {
    type: name || "Error",
    message: message.slice(0, 4000),
    is_tool_error: isToolError,
    status_code: typeof status === "number" ? status : null,
    traceback: stack,
    body,
  };
}

export class DivergenceError extends Error {
  kind: string;
  stepIdx: number | null;
  sourceRunId: string;
  constructor(kind: string, message: string, sourceRunId: string, stepIdx: number | null = null) {
    super(message);
    this.name = "DivergenceError";
    this.kind = kind;
    this.stepIdx = stepIdx;
    this.sourceRunId = sourceRunId;
  }
}

export class Replayer {
  steps = new Map<number, StepDict>();
  consumed = new Set<number>();
  divergence: DivergenceError | null = null;
  constructor(public source: RunDict, steps: StepDict[], public replayRunId: string) {
    for (const s of steps) this.steps.set(s.idx, s);
  }

  private diverge(kind: string, summary: string, stepIdx: number | null): DivergenceError {
    const err = new DivergenceError(kind, summary, this.source.run_id, stepIdx);
    if (!this.divergence) this.divergence = err;
    return err;
  }

  match(idx: number, operation: string, name: string, hash: string): StepDict {
    if (this.divergence) throw this.divergence;
    const same = (s: StepDict) => s.operation === operation && s.name === name && s.request_hash === hash;
    const src = this.steps.get(idx);
    if (src && !this.consumed.has(src.idx) && same(src)) {
      this.consumed.add(src.idx);
      return src;
    }
    // concurrent calls may start in a different order: an identical unused recorded call matches
    for (const s of [...this.steps.values()].sort((a, b) => a.idx - b.idx)) {
      if (!this.consumed.has(s.idx) && same(s)) {
        this.consumed.add(s.idx);
        return s;
      }
    }
    const here = `step ${idx} (${operation} ${JSON.stringify(name)})`;
    if (!src || this.consumed.has(src.idx)) {
      if (!src)
        throw this.diverge(
          "extra_step",
          `replay made ${here}, but the recording has only ${this.steps.size} steps`,
          idx,
        );
    }
    const want = src!;
    const kind = want.operation !== operation || want.name !== name ? "wrong_step" : "request_mismatch";
    throw this.diverge(
      kind,
      `replay ${here} does not match recorded step ${want.idx} (${want.operation} ${JSON.stringify(want.name)})`,
      idx,
    );
  }

  missing(): number[] {
    return [...this.steps.keys()].filter((i) => !this.consumed.has(i)).sort((a, b) => a - b);
  }
}

export interface PendingStep {
  ctx: RunContext;
  idx: number;
  spanId: string;
  parentSpanId: string | null;
  operation: string;
  name: string;
  request: Record<string, any>;
  requestHash: string;
  attributes: Record<string, any>;
  rawRequest: Record<string, any> | null;
  startedAt: string;
  t0: number;
  done: boolean;
  source?: string;
}

export class RunContext {
  steps: StepDict[] = [];
  nextIndex = 0;
  mode: "record" | "replay";
  replayer: Replayer | null = null;
  t0 = performance.now();
  ended = false;

  constructor(public run: RunDict, public store: Store, mode: "record" | "replay" = "record") {
    this.mode = mode;
  }

  nextIdx(): number {
    return this.nextIndex++;
  }

  addStep(step: StepDict): void {
    this.steps.push(step);
    this.store.addStep(step);
  }

  /** Set the run's output (otherwise the callback's return value is used). */
  set output(v: any) {
    this.run.output = toJsonable(v);
    this.outputSet = true;
  }
  get output(): any {
    return this.run.output;
  }
  outputSet = false;

  get runId(): string {
    return this.run.run_id;
  }

  tag(...tags: string[]): void {
    for (const t of tags) if (!this.run.tags.includes(t)) this.run.tags.push(t);
  }
}

export function beginStep(
  operation: string,
  name: string,
  request: Record<string, any>,
  opts: { attributes?: Record<string, any>; rawRequest?: Record<string, any> | null; hashInput?: any } = {},
): PendingStep | null {
  const ctx = current();
  if (!ctx) return null;
  const redactor = getRedactor();
  const attrs: Record<string, any> = { "gen_ai.operation.name": operation, ...(opts.attributes || {}) };
  if (operation === "chat") {
    const pid = promptId(request?.system);
    if (pid) attrs["crashlab.prompt.id"] ??= pid;
  }
  return {
    ctx,
    idx: ctx.nextIdx(),
    spanId: newSpanId(),
    parentSpanId: currentSpanId() ?? ctx.run.span_id ?? null,
    operation,
    name,
    request,
    requestHash: requestHash(redactor.redact(opts.hashInput !== undefined ? opts.hashInput : request)),
    attributes: attrs,
    rawRequest: opts.rawRequest ?? null,
    startedAt: utcNow(),
    t0: performance.now(),
    done: false,
  };
}

function emit(
  p: PendingStep,
  response: any,
  rawResponse: any,
  error: any,
  extra: Record<string, any> | null,
  source?: string,
): StepDict {
  if (p.done) throw new Error("step already finished");
  p.done = true;
  const attrs = { ...p.attributes, ...(extra || {}) };
  const step: StepDict = {
    run_id: p.ctx.run.run_id,
    idx: p.idx,
    span_id: p.spanId,
    parent_span_id: p.parentSpanId,
    operation: p.operation,
    name: p.name,
    attributes: attrs,
    request: p.request,
    response: response ?? null,
    raw_request: p.rawRequest ?? null,
    raw_response: rawResponse ?? null,
    error: error ?? null,
    request_hash: p.requestHash,
    started_at: p.startedAt,
    duration_ms: Math.round((performance.now() - p.t0) * 1000) / 1000,
    source: source ?? p.source ?? "live",
  };
  p.ctx.addStep(step);
  return step;
}

export function finishStep(
  p: PendingStep,
  response: any,
  opts: { rawResponse?: any; attributes?: Record<string, any>; source?: string } = {},
): StepDict {
  return emit(p, response, opts.rawResponse ?? null, null, opts.attributes ?? null, opts.source);
}

export function failStep(
  p: PendingStep,
  exc: any,
  opts: { isToolError?: boolean; response?: any; rawResponse?: any; attributes?: Record<string, any> } = {},
): StepDict {
  const attrs = { "error.type": exc instanceof Error ? exc.name : typeof exc, ...(opts.attributes || {}) };
  return emit(p, opts.response ?? null, opts.rawResponse ?? null, errorInfo(exc, opts.isToolError ?? false), attrs);
}

/** In replay mode: the recorded step this call must reproduce (throws DivergenceError). */
export function replaySource(p: PendingStep): StepDict | null {
  const rp = p.ctx.replayer;
  if (!rp) return null;
  try {
    return rp.match(p.idx, p.operation, p.name, p.requestHash);
  } catch (e) {
    if (!p.done) failStep(p, e);
    throw e;
  }
}

export function finishFrom(p: PendingStep, src: StepDict): StepDict {
  const attrs = { ...src.attributes, ...p.attributes };
  attrs["crashlab.replay.source_step"] = src.idx;
  p.attributes = attrs;
  return emit(p, src.response, src.raw_response, src.error, null, "cassette");
}

/** Run `fn` with this step as the parent span of anything recorded inside it. */
export function withStepSpan<T>(p: PendingStep, fn: () => T): T {
  return spanStorage.run(p.spanId, fn);
}

export function newRunDict(name: string, input: any, tags: string[] = []): RunDict {
  return {
    run_id: newUlid(),
    name,
    entrypoint: null,
    input: input && typeof input === "object" && !Array.isArray(input) ? toJsonable(input) : input === undefined ? {} : { value: toJsonable(input) },
    output: null,
    status: "running",
    outcome: "unknown",
    outcome_reason: null,
    error: null,
    replay_of: null,
    forked_from: null,
    fork_step: null,
    patch: null,
    patch_description: null,
    findings: [],
    checks: [],
    check_config: null,
    diagnosis: null,
    fix_attempts: [],
    started_at: utcNow(),
    ended_at: null,
    code_version: null,
    env: { runtime: "node", node: process.version, platform: process.platform, crashlab_js: VERSION },
    tags: [...tags],
    usage: {
      input_tokens: 0,
      output_tokens: 0,
      total_tokens: 0,
      cost_usd: null,
      steps: 0,
      llm_calls: 0,
      tool_calls: 0,
      errors: 0,
      wall_time_ms: null,
    },
    span_id: newSpanId(),
  };
}

export function summarize(ctx: RunContext): void {
  const steps = ctx.steps;
  let inp = 0, out = 0, tot = 0, cost: number | null = null;
  for (const s of steps) {
    const a = s.attributes || {};
    if (s.operation === "chat") {
      inp += Number(a["gen_ai.usage.input_tokens"]) || 0;
      out += Number(a["gen_ai.usage.output_tokens"]) || 0;
      const t = a["crashlab.usage.total_tokens"];
      tot += t != null ? Number(t) || 0 : (Number(a["gen_ai.usage.input_tokens"]) || 0) + (Number(a["gen_ai.usage.output_tokens"]) || 0);
      const c = a["crashlab.usage.cost_usd"];
      if (typeof c === "number") cost = (cost ?? 0) + c;
    }
  }
  ctx.run.usage = {
    input_tokens: inp,
    output_tokens: out,
    total_tokens: tot,
    cost_usd: cost,
    steps: steps.length,
    llm_calls: steps.filter((s) => s.operation === "chat").length,
    tool_calls: steps.filter((s) => s.operation === "execute_tool").length,
    errors: steps.filter((s) => s.error).length,
    wall_time_ms: Math.round((performance.now() - ctx.t0) * 1000) / 1000,
  };
}

export { storage, deepClone };
