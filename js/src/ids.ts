import { randomBytes } from "node:crypto";

const CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ";
let lastMs = -1;
let lastRand = 0n;

function encode(value: bigint, length: number): string {
  let out = "";
  for (let i = 0; i < length; i++) {
    out = CROCKFORD[Number(value % 32n)] + out;
    value /= 32n;
  }
  return out;
}

/** 26-char Crockford base32 ULID, same scheme as crashlab._ids.new_ulid. */
export function newUlid(): string {
  let ms = Date.now();
  let rand: bigint;
  if (ms <= lastMs) {
    ms = lastMs;
    rand = (lastRand + 1n) & ((1n << 80n) - 1n);
  } else {
    rand = BigInt("0x" + randomBytes(10).toString("hex"));
  }
  lastMs = ms;
  lastRand = rand;
  return encode(BigInt(ms), 10) + encode(rand, 16);
}

export function newSpanId(): string {
  return randomBytes(8).toString("hex");
}

/** UTC timestamp like pydantic's JSON form: 2026-12-25T05:40:47.192643Z (ms precision). */
export function utcNow(): string {
  return new Date().toISOString().replace(/\.(\d{3})Z$/, ".$1000Z");
}
