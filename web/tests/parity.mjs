// Checks the browser pipeline (web/pipeline.js) against the Python reference.
// Run: node web/tests/parity.mjs   (after: python scripts/make_parity_vectors.py)
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import * as P from "../pipeline.js";

const here = fileURLToPath(new URL(".", import.meta.url));
const vectors = JSON.parse(readFileSync(`${here}vectors.json`, "utf8"));

const decode = (s) => Float64Array.from(new Float32Array(Uint8Array.from(Buffer.from(s, "base64")).buffer));
let failures = 0;
function check(name, ok, detail) {
  console.log(`${ok ? "ok  " : "FAIL"} ${name}  ${detail}`);
  if (!ok) failures++;
}
const maxDiff = (a, b) => a.reduce((m, v, i) => Math.max(m, Math.abs(v - b[i])), 0);
const agreement = (a, b) => a.reduce((s, v, i) => s + ((v > 0.5) === (b[i] > 0.5) ? 1 : 0), 0) / a.length;

vectors.cases.forEach((c, ci) => {
  const img = P.makeImage(c.w, c.h, decode(c.input));
  const bg = P.backgroundLevel(img);
  check(`case ${ci} background level`, Math.abs(bg - c.background_level) < 2e-3, `js ${bg.toFixed(4)} py ${c.background_level.toFixed(4)}`);

  for (const [method, ref] of Object.entries(c.methods)) {
    const { out } = P.clean(img, { ...vectors.params, method });
    const d = maxDiff(out.data, decode(ref.out));
    const tol = 1e-4;
    check(`case ${ci} clean ${method}`, d < tol, `max |diff| ${d.toExponential(2)}`);
    for (const [seg, r] of Object.entries(ref.segment)) {
      const mask = P.SEGMENTERS[seg](out);
      const conf = P.confluence(mask);
      const refMask = Float64Array.from(Buffer.from(r.mask, "base64"));
      const agree = agreement(Float64Array.from(mask), refMask);
      check(
        `case ${ci} ${method}/${seg}`,
        Math.abs(conf - r.confluence) < 0.01 && agree > 0.98,
        `confluence js ${(100 * conf).toFixed(2)}% py ${(100 * r.confluence).toFixed(2)}%, pixel agreement ${(100 * agree).toFixed(2)}%`,
      );
    }
  }

  const s = P.usabilityScores(img);
  for (const [k, v] of Object.entries(c.usability)) {
    const ok = Math.abs(s[k] - v) <= 0.01 * Math.abs(v) + 1e-4;
    check(`case ${ci} usability ${k}`, ok, `js ${s[k].toPrecision(4)} py ${v.toPrecision(4)}`);
  }

  for (const [px, r] of Object.entries(c.resize)) {
    const out = P.toWorkingScale(img, Number(px));
    const ok = out.w === r.w && out.h === r.h && maxDiff(out.data, decode(r.data)) < 2e-3;
    check(`case ${ci} resize ${px} um/px`, ok, `${out.w}x${out.h} vs ${r.w}x${r.h}`);
  }
});

// Batch usability rule gives the same flags as Python.
{
  const got = P.batchProblems(vectors.batch.rows);
  const want = vectors.batch.problems;
  check("batch usability flags", JSON.stringify(got) === JSON.stringify(want), JSON.stringify(got));
}

// Growth-curve fit recovers a known logistic.
const t = Array.from({ length: 25 }, (_, i) => i * 4);
const fit = P.fitLogistic(t, t.map((x) => P.logistic(x, 5, 95, 0.08)));
check("logistic fit", fit && Math.abs(fit.k - 95) < 1 && Math.abs(fit.r - 0.08) < 0.005, JSON.stringify(fit));

if (failures) {
  console.error(`\n${failures} parity check(s) failed`);
  process.exit(1);
}
console.log("\nall parity checks passed");
