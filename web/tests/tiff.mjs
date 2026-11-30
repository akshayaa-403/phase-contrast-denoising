// Checks web/tiff.js against Python's reading of the same files.
// Run: node web/tests/tiff.mjs   (fixtures from: python scripts/make_tiff_fixtures.py)
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { decodeTiff } from "../tiff.js";

const dir = fileURLToPath(new URL("./fixtures/", import.meta.url));
const { w, h, pixels } = JSON.parse(readFileSync(`${dir}expected.json`, "utf8"));
let failures = 0;
for (const [name, want] of Object.entries(pixels)) {
  const buf = readFileSync(`${dir}${name}.tif`);
  const img = await decodeTiff(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
  const diff = img.data.reduce((m, v, i) => Math.max(m, Math.abs(v - want[i])), 0);
  const ok = img.w === w && img.h === h && diff < 1e-5;
  console.log(`${ok ? "ok  " : "FAIL"} ${name}  ${img.w}x${img.h} max |diff| ${diff.toExponential(2)}`);
  if (!ok) failures++;
}
if (failures) process.exit(1);
console.log("all TIFF checks passed");
