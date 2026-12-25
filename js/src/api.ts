import { storage, current } from "./context.js";
import { utcNow } from "./ids.js";
import { toJsonable } from "./json.js";
import { Store, type RunDict, type StepDict } from "./store.js";
import {
  DivergenceError,
  Replayer,
  RunContext,
  beginStep,
  errorInfo,
  failStep,
  finishFrom,
  finishStep,
  newRunDict,
  replaySource,
  summarize,
  withStepSpan,
} from "./run.js";

export interface RecordOptions {
  /** Run input, stored on the run (an object, or any value under ``{value}``). */
  input?: any;
  /** Store directory (default ``$CRASHLAB_DIR`` or ``./.crashlab``). */
  dir?: string;
  tags?: string[];
}

export interface RunHandle {
  readonly runId: string;
  /** Set the run output explicitly (default: the callback's return value). */
  output: any;
  tag(...tags: string[]): void;
  /** The recorded run metadata (live object). */
  readonly run: RunDict;
}

function finish(ctx: RunContext, result: any, error: any): void {
  if (!ctx.outputSet && error === undefined && result !== undefined) ctx.run.output = toJsonable(result);
  ctx.run.status = error === undefined ? "ok" : "error";
  if (error !== undefined) ctx.run.error = errorInfo(error);
  ctx.run.ended_at = utcNow();
  summarize(ctx);
  ctx.store.endRun(ctx.run);
  ctx.ended = true;
}

/**
 * Record everything `fn` does (wrapped LLM clients, `tool()` calls) as one run.
 * Returns whatever `fn` returns. Errors are recorded and rethrown.
 */
export async function record<T>(
  name: string,
  fn: (run: RunHandle) => T | Promise<T>,
  options: RecordOptions = {},
): Promise<T> {
  const store = new Store(options.dir);
  const run = newRunDict(name, options.input, options.tags);
  run.tags.push("js");
  const ctx = new RunContext(run, store, "record");
  store.beginRun(run);
  let result: any;
  try {
    result = await storage.run(ctx, () => fn(ctx as unknown as RunHandle));
  } catch (e) {
    finish(ctx, undefined, e);
    throw e;
  }
  finish(ctx, result, undefined);
  return result;
}

export interface ReplayOptions {
  dir?: string;
  /** Also fail when the replay's output differs from the recording (default false). */
  checkOutput?: boolean;
}

export interface ReplayResult<T> {
  result: T;
  /** Id of the new run written for this replay (its ``replay_of`` is the source run). */
  runId: string;
  sourceRunId: string;
}

/**
 * Strict replay: run `fn` again while every wrapped LLM call and `tool()` call is served
 * from the recording, with no network and without running tools. A call that does not
 * match the recording raises DivergenceError; so does a recording with steps the replay
 * never made.
 */
export async function replay<T>(
  runRef: string,
  fn: (run: RunHandle) => T | Promise<T>,
  options: ReplayOptions = {},
): Promise<ReplayResult<T>> {
  const store = new Store(options.dir);
  const { run: source, steps } = store.loadRun(runRef);
  const run = newRunDict(source.name, source.input);
  run.replay_of = source.run_id;
  run.tags = ["js", "replay"];
  const ctx = new RunContext(run, store, "replay");
  ctx.replayer = new Replayer(source, steps, run.run_id);
  store.beginRun(run);
  let result: any;
  let error: any = undefined;
  try {
    result = await storage.run(ctx, () => fn(ctx as unknown as RunHandle));
  } catch (e) {
    error = e;
  }
  const rp = ctx.replayer;
  if (error === undefined && !rp.divergence) {
    const missing = rp.missing();
    if (missing.length) {
      rp.divergence = new DivergenceError(
        "missing_steps",
        `replay ended but recorded step(s) ${missing.join(", ")} were not made`,
        source.run_id,
        missing[0],
      );
      error = rp.divergence;
    } else if (
      options.checkOutput &&
      result !== undefined &&
      JSON.stringify(toJsonable(result)) !== JSON.stringify(source.output)
    ) {
      error = new DivergenceError("output_mismatch", "replay output differs from the recording", source.run_id);
    }
  }
  finish(ctx, result, error);
  if (error !== undefined) throw error;
  return { result, runId: run.run_id, sourceRunId: source.run_id };
}

/** Load a recorded run (with steps) from the store. */
export function load(ref = "last", dir?: string): RunDict & { steps: StepDict[] } {
  const { run, steps } = new Store(dir).loadRun(ref);
  return { ...run, steps };
}

// --- tools ---------------------------------------------------------------------------------

export interface ToolOptions {
  name?: string;
  /** Mark a tool with side effects (informational; strict replay never runs tools). */
  sideEffects?: boolean;
}

function toolArgs(fn: Function, args: any[]): Record<string, any> {
  if (args.length === 1 && args[0] && typeof args[0] === "object" && !Array.isArray(args[0]) && Object.getPrototypeOf(args[0]) === Object.prototype) {
    return { ...args[0] };
  }
  if (args.length === 0) return {};
  return { args: toJsonable(args) };
}

/**
 * Wrap a tool function so each call is recorded as an ``execute_tool`` step.
 * In strict replay the recorded result (or error) is returned and `fn` is not called.
 */
export function tool<F extends (...args: any[]) => any>(fn: F, options: ToolOptions = {}): F {
  const name = options.name ?? fn.name ?? "tool";
  const wrapped = function (this: any, ...args: any[]) {
    const ctx = current();
    if (!ctx) return fn.apply(this, args);
    const request = { args: toolArgs(fn, args) };
    const p = beginStep("execute_tool", name, request, {
      attributes: {
        "gen_ai.tool.name": name,
        "gen_ai.tool.type": "function",
        "crashlab.tool.side_effects": Boolean(options.sideEffects),
      },
    })!;
    const src = replaySource(p);
    if (src) {
      finishFrom(p, src);
      if (src.error) {
        const err = new Error(src.error.message);
        err.name = src.error.type || "Error";
        if (fn.constructor?.name === "AsyncFunction") return Promise.reject(err);
        throw err;
      }
      return (src.response || {}).result;
    }
    let result: any;
    try {
      result = withStepSpan(p, () => fn.apply(this, args));
    } catch (e) {
      failStep(p, e, { isToolError: true });
      throw e;
    }
    if (result && typeof result.then === "function") {
      return Promise.resolve(result).then(
        (v) => {
          finishStep(p, { result: toJsonable(v) });
          return v;
        },
        (e) => {
          failStep(p, e, { isToolError: true });
          throw e;
        },
      );
    }
    finishStep(p, { result: toJsonable(result) });
    return result;
  };
  Object.defineProperty(wrapped, "name", { value: name });
  return wrapped as unknown as F;
}

export { DivergenceError };
