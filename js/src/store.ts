/** Local run store: ``.crashlab/index.sqlite`` + ``.crashlab/runs/<run_id>/cassette.jsonl``.
 *
 * Same layout as the Python library, so ``crashlab ls/show/diagnose`` read JS runs.
 */
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { spawnSync } from "node:child_process";
import { createRequire } from "node:module";
import { getRedactor } from "./redact.js";

export const ENV_DIR = "CRASHLAB_DIR";
const SAFE_RUN_ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;

export function crashlabDir(dir?: string): string {
  return path.resolve(dir || process.env[ENV_DIR] || ".crashlab");
}

export interface StepDict {
  run_id: string;
  idx: number;
  span_id: string;
  parent_span_id: string | null;
  operation: string;
  name: string;
  attributes: Record<string, any>;
  request: Record<string, any>;
  response: Record<string, any> | null;
  raw_request: Record<string, any> | null;
  raw_response: Record<string, any> | null;
  error: Record<string, any> | null;
  request_hash: string;
  started_at: string;
  duration_ms: number;
  source: string;
}

export interface RunDict {
  run_id: string;
  name: string;
  entrypoint: string | null;
  input: Record<string, any>;
  output: any;
  status: "running" | "ok" | "error";
  outcome: string;
  outcome_reason: string | null;
  error: Record<string, any> | null;
  replay_of: string | null;
  forked_from: string | null;
  fork_step: number | null;
  patch: any;
  patch_description: string | null;
  findings: any[];
  checks: any[];
  check_config: any;
  diagnosis: any;
  fix_attempts: any[];
  started_at: string;
  ended_at: string | null;
  code_version: string | null;
  env: Record<string, any>;
  tags: string[];
  usage: Record<string, any>;
  span_id: string | null;
  [k: string]: any;
}

const STATE_ATTR = "crashlab.error.state";

/** Cassette line: seq/op/hash renames, first keys seq, op, name, hash (store/cassette.py). */
export function stepToLine(step: StepDict): Record<string, any> {
  let d: Record<string, any> = { ...step };
  const err = d.error;
  if (err && typeof err === "object" && "state" in err) {
    const e = { ...err };
    const state = e.state;
    delete e.state;
    d = { ...d, error: e };
    if (state !== null && state !== undefined) d.attributes = { ...(d.attributes || {}), [STATE_ATTR]: state };
  }
  const ren: Record<string, string> = { idx: "seq", operation: "op", request_hash: "hash" };
  const renamed: Record<string, any> = {};
  for (const [k, v] of Object.entries(d)) renamed[ren[k] ?? k] = v;
  const ordered: Record<string, any> = {};
  for (const k of ["seq", "op", "name", "hash"]) if (k in renamed) ordered[k] = renamed[k];
  for (const [k, v] of Object.entries(renamed)) if (!(k in ordered)) ordered[k] = v;
  return ordered;
}

export function lineToStep(line: Record<string, any>): StepDict {
  const rev: Record<string, string> = { seq: "idx", op: "operation", hash: "request_hash" };
  const d: Record<string, any> = {};
  for (const [k, v] of Object.entries(line)) d[rev[k] ?? k] = v;
  const attrs = d.attributes;
  if (attrs && typeof attrs === "object" && STATE_ATTR in attrs) {
    const a = { ...attrs };
    const state = a[STATE_ATTR];
    delete a[STATE_ATTR];
    d.attributes = a;
    if (d.error && typeof d.error === "object" && d.error.state == null) d.error = { ...d.error, state };
  }
  return d as StepDict;
}

// --- SQLite index ------------------------------------------------------------------------

const SCHEMA = `
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    entrypoint TEXT,
    status TEXT NOT NULL,
    outcome TEXT NOT NULL,
    outcome_reason TEXT,
    parent_run_id TEXT,
    fork_at INTEGER,
    replay_of TEXT,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    code_version TEXT,
    steps INTEGER NOT NULL DEFAULT 0,
    llm_calls INTEGER NOT NULL DEFAULT 0,
    tool_calls INTEGER NOT NULL DEFAULT 0,
    errors INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    flag_count INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL,
    max_severity TEXT,
    tags_json TEXT,
    run_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS runs_name ON runs(name);
CREATE TABLE IF NOT EXISTS steps (
    run_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    span_id TEXT NOT NULL,
    parent_span_id TEXT,
    operation TEXT NOT NULL,
    name TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    tool_call_id TEXT,
    finish_reason TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    error_type TEXT,
    error_message TEXT,
    started_at TEXT NOT NULL,
    duration_ms REAL NOT NULL,
    source TEXT NOT NULL,
    PRIMARY KEY (run_id, idx)
);
CREATE TABLE IF NOT EXISTS flags (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    step_idx INTEGER,
    detector TEXT NOT NULL,
    severity TEXT NOT NULL,
    message TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS flags_run ON flags(run_id);
CREATE TABLE IF NOT EXISTS diagnoses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    diagnosis_json TEXT NOT NULL
);
`;

const RANK: Record<string, number> = { info: 0, warn: 1, error: 2, critical: 3 };

function sqlInt(v: any, dflt: number | null = null): number | null {
  if (typeof v === "boolean") return v ? 1 : 0;
  if (typeof v === "number" && Number.isFinite(v)) return Math.trunc(v);
  return dflt;
}
function sqlText(v: any): string | null {
  if (v === null || v === undefined) return null;
  if (typeof v === "string") return v;
  try {
    return JSON.stringify(v);
  } catch {
    return String(v);
  }
}
function sqlReal(v: any, dflt: number | null = 0): number | null {
  if (typeof v === "boolean") return v ? 1 : 0;
  if (typeof v === "number" && Number.isFinite(v)) return v;
  return dflt;
}

function runRow(run: Record<string, any>): Record<string, any> {
  const usage = run.usage || {};
  const findings: any[] = [...(run.findings || run.flags || [])];
  let maxSev: string | null = null;
  for (const f of findings) {
    const s = f?.severity ?? "info";
    if (maxSev === null || (RANK[s] ?? 0) > (RANK[maxSev] ?? 0)) maxSev = s;
  }
  return {
    run_id: run.run_id,
    name: run.name,
    entrypoint: run.entrypoint ?? null,
    status: run.status,
    outcome: run.outcome,
    outcome_reason: run.outcome_reason ?? null,
    parent_run_id: run.forked_from ?? null,
    fork_at: sqlInt(run.fork_step),
    replay_of: run.replay_of ?? null,
    started_at: run.started_at,
    ended_at: run.ended_at ?? null,
    code_version: run.code_version ?? null,
    steps: sqlInt(usage.steps ?? 0, 0),
    llm_calls: sqlInt(usage.llm_calls ?? 0, 0),
    tool_calls: sqlInt(usage.tool_calls ?? 0, 0),
    errors: sqlInt(usage.errors ?? 0, 0),
    input_tokens: sqlInt(usage.input_tokens ?? 0, 0),
    output_tokens: sqlInt(usage.output_tokens ?? 0, 0),
    total_tokens: sqlInt(usage.total_tokens ?? 0, 0),
    flag_count: findings.length,
    cost_usd: sqlReal(usage.cost_usd, null),
    max_severity: maxSev,
    tags_json: JSON.stringify([...(run.tags || [])]),
    run_json: JSON.stringify(run),
  };
}

function stepRow(step: Record<string, any>): Record<string, any> {
  const attrs = step.attributes || {};
  const err = step.error || {};
  const reasons = attrs["gen_ai.response.finish_reasons"] || [];
  return {
    run_id: step.run_id,
    idx: sqlInt(step.idx, 0),
    span_id: step.span_id,
    parent_span_id: step.parent_span_id ?? null,
    operation: step.operation,
    name: step.name,
    request_hash: step.request_hash,
    tool_call_id: sqlText(attrs["gen_ai.tool.call.id"]),
    finish_reason: sqlText(Array.isArray(reasons) && reasons.length ? reasons[0] : null),
    input_tokens: sqlInt(attrs["gen_ai.usage.input_tokens"]),
    output_tokens: sqlInt(attrs["gen_ai.usage.output_tokens"]),
    error_type: sqlText(err.type),
    error_message: sqlText(err.message),
    started_at: step.started_at,
    duration_ms: sqlReal(step.duration_ms ?? 0),
    source: step.source ?? "live",
  };
}

function flagRow(f: any): [any, any, any, any] {
  const step = f.step ?? f.step_idx ?? null;
  return [sqlInt(step), sqlText(f.kind || f.detector || "?"), sqlText(f.severity ?? "warn"), sqlText(f.message ?? "")];
}

type Op = { kind: "run"; run: Record<string, any> } | { kind: "step"; step: Record<string, any> };

interface Backend {
  apply(ops: Op[]): void;
}

const require_ = createRequire(moduleUrl());

/** import.meta.url in ESM; in the CommonJS build (and `node -e`) fall back to this file / cwd. */
function moduleUrl(): string {
  try {
    const u = (import.meta as any).url;
    if (typeof u === "string" && u.startsWith("file:")) return u;
  } catch {
    /* CJS */
  }
  if (typeof __filename !== "undefined" && path.isAbsolute(__filename)) return pathToFileURL(__filename).href;
  return pathToFileURL(path.join(process.cwd(), "index.js")).href;
}
declare const __filename: string | undefined;

function migrate(exec: (sql: string) => void, cols: (table: string) => Set<string>): void {
  exec(SCHEMA);
  const c = cols("runs");
  const add = (t: string, col: string, decl: string) => {
    try {
      exec(`ALTER TABLE ${t} ADD COLUMN ${col} ${decl}`);
    } catch (e: any) {
      if (!String(e?.message).includes("duplicate column")) throw e;
    }
  };
  if (!c.has("replay_of")) add("runs", "replay_of", "TEXT");
  if (!c.has("cost_usd")) {
    add("runs", "cost_usd", "REAL");
    add("runs", "max_severity", "TEXT");
  }
  if (!c.has("tags_json")) add("runs", "tags_json", "TEXT");
  const d = cols("diagnoses");
  if (!d.has("cache_key")) {
    add("diagnoses", "cache_key", "TEXT");
    add("diagnoses", "model", "TEXT");
  }
  exec("CREATE INDEX IF NOT EXISTS diagnoses_key ON diagnoses(run_id, cache_key)");
  exec("INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', '5')");
}

function upsertSql(row: Record<string, any>): string {
  const cols = Object.keys(row);
  return (
    `INSERT INTO runs (${cols.join(", ")}) VALUES (${cols.map((c) => ":" + c).join(", ")}) ` +
    `ON CONFLICT(run_id) DO UPDATE SET ${cols.filter((c) => c !== "run_id").map((c) => `${c}=excluded.${c}`).join(", ")}`
  );
}
function insertStepSql(row: Record<string, any>): string {
  const cols = Object.keys(row);
  return `INSERT OR REPLACE INTO steps (${cols.join(", ")}) VALUES (${cols.map((c) => ":" + c).join(", ")})`;
}

/** node:sqlite (Node >= 22.13, unflagged). */
class NodeSqliteBackend implements Backend {
  constructor(private dbPath: string, private mod: any) {}
  apply(ops: Op[]): void {
    fs.mkdirSync(path.dirname(this.dbPath), { recursive: true });
    const db = new this.mod.DatabaseSync(this.dbPath, { timeout: 30000 });
    try {
      db.exec("PRAGMA busy_timeout=30000");
      try {
        db.exec("PRAGMA journal_mode=WAL");
      } catch {
        /* another process may hold it */
      }
      db.exec("PRAGMA synchronous=NORMAL");
      const cols = (t: string) => new Set<string>(db.prepare(`PRAGMA table_info(${t})`).all().map((r: any) => String(r.name)));
      migrate((s) => db.exec(s), cols);
      db.exec("BEGIN IMMEDIATE");
      try {
        for (const op of ops) {
          if (op.kind === "run") {
            const row = runRow(op.run);
            db.prepare(upsertSql(row)).run(row);
            db.prepare("DELETE FROM flags WHERE run_id = ?").run(row.run_id);
            const ins = db.prepare("INSERT INTO flags (run_id, step_idx, detector, severity, message) VALUES (?, ?, ?, ?, ?)");
            for (const f of op.run.findings || op.run.flags || []) ins.run(row.run_id, ...flagRow(f));
          } else {
            const row = stepRow(op.step);
            db.prepare(insertStepSql(row)).run(row);
          }
        }
        db.exec("COMMIT");
      } catch (e) {
        db.exec("ROLLBACK");
        throw e;
      }
    } finally {
      db.close();
    }
  }
}

/** Fallback for Node 18-22.12: Python's stdlib sqlite3 (the crashlab CLI needs Python anyway). */
const PY_WRITER = `
import json, sqlite3, sys
req = json.load(sys.stdin)
conn = sqlite3.connect(req["db"], timeout=30)
conn.execute("PRAGMA busy_timeout=30000")
try:
    conn.execute("PRAGMA journal_mode=WAL")
except sqlite3.Error:
    pass
conn.execute("PRAGMA synchronous=NORMAL")
conn.executescript(req["schema"])
def cols(t):
    return {r[1] for r in conn.execute("PRAGMA table_info(%s)" % t)}
def add(t, c, d):
    try:
        conn.execute("ALTER TABLE %s ADD COLUMN %s %s" % (t, c, d))
    except sqlite3.OperationalError as e:
        if "duplicate column" not in str(e):
            raise
c = cols("runs")
if "replay_of" not in c:
    add("runs", "replay_of", "TEXT")
if "cost_usd" not in c:
    add("runs", "cost_usd", "REAL")
    add("runs", "max_severity", "TEXT")
if "tags_json" not in c:
    add("runs", "tags_json", "TEXT")
d = cols("diagnoses")
if "cache_key" not in d:
    add("diagnoses", "cache_key", "TEXT")
    add("diagnoses", "model", "TEXT")
conn.execute("CREATE INDEX IF NOT EXISTS diagnoses_key ON diagnoses(run_id, cache_key)")
conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', '5')")
for sql, params in req["statements"]:
    conn.execute(sql, params)
conn.commit()
conn.close()
`;

class PythonSqliteBackend implements Backend {
  constructor(private dbPath: string, private python: string) {}
  apply(ops: Op[]): void {
    fs.mkdirSync(path.dirname(this.dbPath), { recursive: true });
    const statements: [string, any][] = [];
    for (const op of ops) {
      if (op.kind === "run") {
        const row = runRow(op.run);
        statements.push([upsertSql(row), row]);
        statements.push(["DELETE FROM flags WHERE run_id = ?", [row.run_id]]);
        for (const f of op.run.findings || op.run.flags || [])
          statements.push([
            "INSERT INTO flags (run_id, step_idx, detector, severity, message) VALUES (?, ?, ?, ?, ?)",
            [row.run_id, ...flagRow(f)],
          ]);
      } else {
        const row = stepRow(op.step);
        statements.push([insertStepSql(row), row]);
      }
    }
    const res = spawnSync(this.python, ["-c", PY_WRITER], {
      input: JSON.stringify({ db: this.dbPath, schema: SCHEMA, statements }),
      encoding: "utf8",
      timeout: 60000,
    });
    if (res.status !== 0) throw new Error(`crashlab: could not update the SQLite index: ${res.stderr || res.error}`);
  }
}

let warnedNoIndex = false;

function pickBackend(dbPath: string): Backend | null {
  const forced = process.env.CRASHLAB_JS_SQLITE; // "node" | "python" | "none" (mainly for tests)
  if (forced !== "python" && forced !== "none") {
    try {
      const mod = require_("node:sqlite");
      if (mod?.DatabaseSync) return new NodeSqliteBackend(dbPath, mod);
    } catch {
      /* not available on this Node */
    }
    if (forced === "node") throw new Error("node:sqlite is not available");
  }
  if (forced !== "none") {
    for (const py of [process.env.CRASHLAB_JS_PYTHON, "python3", "python"].filter(Boolean) as string[]) {
      const probe = spawnSync(py, ["-c", "import sqlite3"], { encoding: "utf8", timeout: 20000 });
      if (probe.status === 0) return new PythonSqliteBackend(dbPath, py);
    }
  }
  if (!warnedNoIndex) {
    warnedNoIndex = true;
    console.warn(
      "crashlab: no SQLite writer available (needs Node >= 22.13 or python3); runs are written as " +
        "run.json + cassette.jsonl but will not appear in `crashlab ls` until indexed.",
    );
  }
  return null;
}

// --- Store ---------------------------------------------------------------------
export class Store {
  readonly root: string;
  private backend: Backend | null | undefined;

  constructor(root?: string) {
    this.root = crashlabDir(root);
  }

  runDir(runId: string): string {
    if (!SAFE_RUN_ID.test(runId)) throw new Error(`not a valid run id: ${JSON.stringify(runId)}`);
    return path.join(this.root, "runs", runId);
  }

  cassettePath(runId: string): string {
    return path.join(this.runDir(runId), "cassette.jsonl");
  }

  private index(): Backend | null {
    if (this.backend === undefined) this.backend = pickBackend(path.join(this.root, "index.sqlite"));
    return this.backend;
  }

  private indexApply(ops: Op[]): void {
    const b = this.index();
    if (!b) return;
    try {
      b.apply(ops);
    } catch (e) {
      // the cassette and run.json are the portable record; never break the agent over the index
      console.warn(String((e as Error)?.message ?? e));
    }
  }

  private writeRun(run: RunDict): void {
    const data = getRedactor().redact(run);
    const dir = this.runDir(run.run_id);
    fs.mkdirSync(dir, { recursive: true });
    const p = path.join(dir, "run.json");
    const tmp = p + ".tmp";
    fs.writeFileSync(tmp, JSON.stringify(data, null, 2), "utf8");
    fs.renameSync(tmp, p);
    this.indexApply([{ kind: "run", run: data }]);
  }

  beginRun(run: RunDict): void {
    fs.mkdirSync(this.runDir(run.run_id), { recursive: true });
    const c = this.cassettePath(run.run_id);
    if (!fs.existsSync(c)) fs.writeFileSync(c, "");
    this.writeRun(run);
  }

  addStep(step: StepDict): void {
    const data = getRedactor().redact(step);
    fs.mkdirSync(this.runDir(step.run_id), { recursive: true });
    fs.appendFileSync(this.cassettePath(step.run_id), JSON.stringify(stepToLine(data)) + "\n", "utf8");
    this.indexApply([{ kind: "step", step: data }]);
  }

  endRun(run: RunDict): void {
    this.writeRun(run);
  }

  /** Load a run with its steps by id, unique id prefix, or "last". */
  loadRun(ref = "last"): { run: RunDict; steps: StepDict[] } {
    const id = this.resolve(ref);
    const run = JSON.parse(fs.readFileSync(path.join(this.runDir(id), "run.json"), "utf8"));
    return { run, steps: this.readCassette(id) };
  }

  readCassette(runId: string): StepDict[] {
    const p = this.cassettePath(runId);
    if (!fs.existsSync(p)) return [];
    const steps: StepDict[] = [];
    for (const line of fs.readFileSync(p, "utf8").split("\n")) {
      if (!line.trim()) continue;
      try {
        steps.push(lineToStep(JSON.parse(line)));
      } catch {
        /* skip a torn last line */
      }
    }
    return steps.sort((a, b) => a.idx - b.idx);
  }

  listRunIds(): string[] {
    const dir = path.join(this.root, "runs");
    if (!fs.existsSync(dir)) return [];
    return fs
      .readdirSync(dir)
      .filter((n) => SAFE_RUN_ID.test(n) && fs.existsSync(path.join(dir, n, "run.json")))
      .sort()
      .reverse();
  }

  resolve(ref: string): string {
    const ids = this.listRunIds();
    if (ref === "last" || ref === "latest") {
      if (!ids.length) throw new Error(`no runs recorded yet in ${this.root}`);
      return ids[0];
    }
    if (ids.includes(ref.toUpperCase())) return ref.toUpperCase();
    const m = ids.filter((i) => i.startsWith(ref.toUpperCase()));
    if (!m.length) throw new Error(`no run matching ${JSON.stringify(ref)} in ${this.root}`);
    if (m.length > 1) throw new Error(`run id prefix ${JSON.stringify(ref)} is ambiguous (${m.length} matches)`);
    return m[0];
  }
}
