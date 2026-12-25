import { AsyncLocalStorage } from "node:async_hooks";
import type { RunContext } from "./run.js";

export const storage = new AsyncLocalStorage<RunContext>();
export const spanStorage = new AsyncLocalStorage<string>();

export function current(): RunContext | undefined {
  return storage.getStore();
}

export function currentSpanId(): string | undefined {
  return spanStorage.getStore();
}

/** The run being recorded or replayed in the current async context, if any. */
export function currentRun(): RunContext | undefined {
  return storage.getStore();
}
