/** Secret redaction, a port of crashlab.store.redact (same keys, same patterns). */

export const REDACTED = "[REDACTED]";

const DEFAULT_SENSITIVE_KEYS = new RegExp(
  "^(?:.*?(?:authorization|api[-_]?key|access[-_]?token|refresh[-_]?token|" +
    "id[-_]?token|auth[-_]?token|api[-_]?token|bearer[-_]?token|session[-_]?token|" +
    "client[-_]?secret|secret[-_]?(?:access[-_]?)?key|private[-_]?key|password|passwd)" +
    "|(?:.*[-_])?(?:secret|cookie)|token)$",
  "i",
);

interface Pat {
  re: RegExp;
  secretGroup: boolean;
  keytail: boolean;
}

// Python patterns; inline (?i) flags become the i flag, (?i:basic) becomes [Bb]...
const PATTERNS: Pat[] = [
  { re: /sk-(?:proj-|ant-(?:api\d+-)?|or-v1-)?[A-Za-z0-9_\-]{16,}/g, secretGroup: false, keytail: false },
  { re: /bearer(?<!\wbearer)\s+[A-Za-z0-9._\-~+/]{8,}=*/gi, secretGroup: false, keytail: false },
  { re: /AKIA(?<!\wAKIA)[0-9A-Z]{16}\b/g, secretGroup: false, keytail: false },
  { re: /gh(?<!\wgh)[pousr]_[A-Za-z0-9]{20,}\b/g, secretGroup: false, keytail: false },
  { re: /github_pat_(?<!\wgithub_pat_)[A-Za-z0-9_]{20,}\b/g, secretGroup: false, keytail: false },
  { re: /xai-(?<!\wxai-)[A-Za-z0-9]{20,}\b/g, secretGroup: false, keytail: false },
  { re: /AIza(?<!\wAIza)[0-9A-Za-z_\-]{35}\b/g, secretGroup: false, keytail: false },
  { re: /xox(?<!\wxox)[abprs]-[A-Za-z0-9-]{10,}\b/g, secretGroup: false, keytail: false },
  { re: /hf_(?<!\whf_)[A-Za-z0-9]{20,}\b/g, secretGroup: false, keytail: false },
  { re: /gsk_(?<!\wgsk_)[A-Za-z0-9]{20,}\b/g, secretGroup: false, keytail: false },
  { re: /AQ\.Ab8(?<!\wAQ\.Ab8)[A-Za-z0-9_\-]{8,}\b/g, secretGroup: false, keytail: false },
  { re: /:\/\/[^/\s:@]{1,256}:(?<secret>[^/\s@]{1,256})@/g, secretGroup: true, keytail: false },
  {
    re: /[?&](?:api[_-]?key|apikey|key|(?:access|auth|id|refresh)[_-]?token|token|client[_-]?secret|secret|password|sig|signature)=(?<secret>[^&\s"'#]{4,})/gi,
    secretGroup: true,
    keytail: false,
  },
  {
    re: /(?:API_?KEY|_TOKEN|_SECRET|SECRET_KEY|ACCESS_KEY|PASSWORD|PASSWD)(?![A-Za-z0-9_])['"]?\s*[=:]\s*['"]?(?<secret>[^\s'"&,;]{4,})/g,
    secretGroup: true,
    keytail: false,
  },
  {
    re: /(?<keytail>key|Key|KEY|token|Token|TOKEN|secret|Secret|SECRET|password|Password|PASSWORD|passwd|PASSWD)["']\s*:\s*["'](?<secret>[^"'\\]+)/g,
    secretGroup: true,
    keytail: true,
  },
  {
    re: /uthorization(?<=[Aa]uthorization)["']?\s*[:=]\s*["']?[Bb][Aa][Ss][Ii][Cc]\s+(?<secret>[A-Za-z0-9+/]{8,}={0,2})/g,
    secretGroup: true,
    keytail: false,
  },
];

const KEY_NAME_BEFORE = /[\w-]{0,64}$/;

/** Span [start, end) to replace within a match, or null when it is not a secret. */
function secretSpan(m: RegExpExecArray, p: Pat): [number, number] | null {
  const idx = m.indices;
  if (p.keytail && idx?.groups?.keytail) {
    const head = m.input.slice(Math.max(0, m.index - 64), m.index);
    const before: RegExpExecArray | null = KEY_NAME_BEFORE.exec(head);
    const name = (before ? before[0] : "") + m.groups!.keytail;
    if (!DEFAULT_SENSITIVE_KEYS.test(name)) return null;
  }
  if (p.secretGroup && idx?.groups?.secret) {
    const [a, b] = idx.groups.secret;
    return [a, b];
  }
  if (p.secretGroup && m.groups?.secret === undefined) return null;
  return [m.index, m.index + m[0].length];
}

function withIndices(re: RegExp): RegExp {
  const flags = re.flags.includes("d") ? re.flags : re.flags + "d";
  return new RegExp(re.source, flags);
}
const COMPILED = PATTERNS.map((p) => ({ ...p, re: withIndices(p.re) }));

function storable(value: string): string {
  // lone surrogates cannot be written as UTF-8: keep them as a visible escape
  return value.replace(/[\ud800-\udbff](?![\udc00-\udfff])|(?<![\ud800-\udbff])[\udc00-\udfff]/g, (c) =>
    "\\u" + c.charCodeAt(0).toString(16).padStart(4, "0"),
  );
}

export class Redactor {
  private keyPatterns: RegExp[] = [DEFAULT_SENSITIVE_KEYS];
  private extra: Pat[] = [];
  private hooks: ((s: string) => string)[] = [];

  addPattern(pattern: RegExp | string): void {
    const re = typeof pattern === "string" ? new RegExp(pattern, "g") : pattern;
    this.extra.push({
      re: withIndices(new RegExp(re.source, re.flags.replace(/[gy]/g, "") + "g")),
      secretGroup: re.source.includes("(?<secret>"),
      keytail: false,
    });
  }

  addKey(pattern: RegExp | string): void {
    this.keyPatterns.push(typeof pattern === "string" ? new RegExp(pattern, "i") : pattern);
  }

  addHook(hook: (s: string) => string): void {
    this.hooks.push(hook);
  }

  sensitiveKey(key: string): boolean {
    return this.keyPatterns.some((p) => {
      p.lastIndex = 0;
      return p.test(key);
    });
  }

  private patterns(): Pat[] {
    return this.extra.length ? [...COMPILED, ...this.extra] : COMPILED;
  }

  redactStr(value: string): string {
    let out = storable(value);
    for (const p of this.patterns()) {
      const re = p.re;
      re.lastIndex = 0;
      let res = "";
      let last = 0;
      let m: RegExpExecArray | null;
      while ((m = re.exec(out)) !== null) {
        if (m[0].length === 0) {
          re.lastIndex++;
          continue;
        }
        const span = secretSpan(m, p);
        res += out.slice(last, m.index);
        if (span === null) res += m[0];
        else res += out.slice(m.index, span[0]) + REDACTED + out.slice(span[1], m.index + m[0].length);
        last = m.index + m[0].length;
      }
      res += out.slice(last);
      out = res;
    }
    for (const h of this.hooks) out = h(out);
    return out;
  }

  redact(obj: any): any {
    if (typeof obj === "string") return this.redactStr(obj);
    if (Array.isArray(obj)) {
      if (
        obj.length === 2 &&
        typeof obj[0] === "string" &&
        typeof obj[1] === "string" &&
        this.sensitiveKey(obj[0]) &&
        obj[1]
      ) {
        return [obj[0], REDACTED];
      }
      return this.acrossItems(obj, obj.map((v) => this.redact(v)));
    }
    if (obj && typeof obj === "object") {
      const out: Record<string, any> = {};
      for (const [k0, v] of Object.entries(obj)) {
        const k = storable(k0);
        if (this.sensitiveKey(k) && v !== null && v !== "" && typeof v !== "boolean") out[k] = REDACTED;
        else out[k] = this.redact(v);
      }
      return out;
    }
    return obj;
  }

  /** A secret split over consecutive strings of a list is redacted in every piece it spans. */
  private acrossItems(orig: any[], items: any[]): any[] {
    let start = 0;
    while (start < orig.length) {
      if (typeof orig[start] !== "string") {
        start++;
        continue;
      }
      let end = start;
      while (end < orig.length && typeof orig[end] === "string") end++;
      if (end - start > 1) this.redactRun(orig, items, start, end);
      start = end;
    }
    return items;
  }

  private redactRun(orig: string[], items: any[], start: number, end: number): void {
    const bounds: [number, number][] = [];
    let at = 0;
    for (let i = start; i < end; i++) {
      bounds.push([at, at + orig[i].length]);
      at += orig[i].length;
    }
    const joined = orig.slice(start, end).join("");
    const cuts = new Map<number, [number, number][]>();
    for (const p of this.patterns()) {
      const re = p.re;
      re.lastIndex = 0;
      let m: RegExpExecArray | null;
      while ((m = re.exec(joined)) !== null) {
        if (m[0].length === 0) {
          re.lastIndex++;
          continue;
        }
        const span = secretSpan(m, p);
        if (!span) continue;
        const [ms, me] = span;
        const mEnd = m!.index + m![0].length;
        if (bounds.some(([a, b]) => a <= m!.index && mEnd <= b)) continue;
        bounds.forEach(([a, b], k) => {
          if (a < me && ms < b) {
            if (!cuts.has(k)) cuts.set(k, []);
            cuts.get(k)!.push([Math.max(ms, a) - a, Math.min(me, b) - a]);
          }
        });
      }
    }
    for (const [k, spans] of cuts) {
      const merged: [number, number][] = [];
      for (const [a, b] of [...spans].sort((x, y) => x[0] - y[0] || x[1] - y[1])) {
        if (merged.length && a <= merged[merged.length - 1][1])
          merged[merged.length - 1][1] = Math.max(merged[merged.length - 1][1], b);
        else merged.push([a, b]);
      }
      let text = orig[start + k];
      for (const [a, b] of merged.reverse()) text = text.slice(0, a) + REDACTED + text.slice(b);
      items[start + k] = this.redactStr(text);
    }
  }
}

const defaultRedactor = new Redactor();
export function getRedactor(): Redactor {
  return defaultRedactor;
}
export function redact(obj: any): any {
  return defaultRedactor.redact(obj);
}
