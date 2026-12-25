// CommonJS build: bundle the ESM sources with esbuild, and rename the declaration files to .d.cts
import fs from "node:fs";
import path from "node:path";
import { build } from "esbuild";

await build({
  entryPoints: ["src/index.ts"],
  bundle: true,
  platform: "node",
  format: "cjs",
  target: "node18",
  outfile: "dist/index.cjs",
  logLevel: "warning",
});

const src = "dist/cjs-types";
for (const f of fs.readdirSync(src)) {
  if (f.endsWith(".d.ts")) fs.renameSync(path.join(src, f), path.join("dist", f.replace(/\.d\.ts$/, ".d.cts")));
}
fs.rmSync(src, { recursive: true, force: true });
