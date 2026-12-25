/** JSON helpers that mirror Python's json.dumps behaviour where it matters. */
import { createHash } from "node:crypto";

/** Convert any value to plain JSON data (like Python's to_jsonable, best effort). */
export function toJsonable(obj: unknown, depth = 0): any {
  if (obj === null || obj === undefined) return null;
  const t = typeof obj;
  if (t === "string" || t === "boolean") return obj;
  if (t === "number") return Number.isFinite(obj as number) ? obj : String(obj);
  if (t === "bigint") return (obj as bigint).toString();
  if (t === "function" || t === "symbol") return String(obj);
  if (depth > 50) return String(obj);
  if (obj instanceof Date) return obj.toISOString();
  if (obj instanceof Error) return String(obj.message);
  if (obj instanceof Uint8Array) return `<binary ${obj.byteLength} bytes>`;
  if (Array.isArray(obj)) return obj.map((v) => toJsonable(v, depth + 1));
  if (obj instanceof Map)
    return Object.fromEntries([...obj].map(([k, v]) => [String(k), toJsonable(v, depth + 1)]));
  if (obj instanceof Set) return [...obj].map((v) => toJsonable(v, depth + 1));
  const anyObj = obj as any;
  if (typeof anyObj.toJSON === "function") {
    try {
      return toJsonable(anyObj.toJSON(), depth + 1);
    } catch {
      /* fall through */
    }
  }
  const out: Record<string, any> = {};
  for (const k of Object.keys(anyObj)) {
    const v = anyObj[k];
    if (typeof v === "function" || v === undefined) continue;
    out[k] = toJsonable(v, depth + 1);
  }
  return out;
}

function pyFloat(n: number): string {
  // Python repr of a float: integral floats keep ".0"; exponent form has >= 2 exponent digits.
  if (Number.isInteger(n) && Math.abs(n) < 1e16) return n.toFixed(1);
  let s = String(n);
  const m = /^(-?\d+(?:\.\d+)?)e([+-])(\d+)$/.exec(s);
  if (m) s = `${m[1]}e${m[2]}${m[3].padStart(2, "0")}`;
  return s;
}

function cmpCodePoints(a: string, b: string): number {
  // Python sorts strings by code point; JS default sort is by UTF-16 code unit.
  const ai = Array.from(a);
  const bi = Array.from(b);
  const n = Math.min(ai.length, bi.length);
  for (let i = 0; i < n; i++) {
    const d = ai[i].codePointAt(0)! - bi[i].codePointAt(0)!;
    if (d) return d;
  }
  return ai.length - bi.length;
}

/** Python ``json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)``. */
export function canonicalJson(obj: any): string {
  if (obj === null || obj === undefined) return "null";
  if (typeof obj === "boolean") return obj ? "true" : "false";
  if (typeof obj === "number") return Number.isInteger(obj) ? String(obj) : pyFloat(obj);
  if (typeof obj === "string") return JSON.stringify(obj);
  if (Array.isArray(obj)) return "[" + obj.map(canonicalJson).join(",") + "]";
  if (typeof obj === "object") {
    const keys = Object.keys(obj).sort(cmpCodePoints);
    return "{" + keys.map((k) => JSON.stringify(k) + ":" + canonicalJson(obj[k])).join(",") + "}";
  }
  return JSON.stringify(String(obj));
}

export function requestHash(obj: unknown): string {
  return createHash("sha256").update(canonicalJson(toJsonable(obj)), "utf8").digest("hex");
}

export function deepClone<T>(v: T): T {
  return v === undefined ? v : JSON.parse(JSON.stringify(v));
}
