// Runs the pipeline off the main thread so the page stays responsive.
import { analyzeImage, makeImage } from "./pipeline.js";

function toBytes(img, lo, hi) {
  const out = new Uint8ClampedArray(img.w * img.h);
  const span = Math.max(hi - lo, 1e-6);
  for (let i = 0; i < out.length; i++) out[i] = ((img.data[i] - lo) / span) * 255;
  return out;
}

function displayRange(data) {
  // 0.5th-99.5th percentile from a subsample: robust to dust and hot pixels.
  const step = Math.max(1, Math.floor(data.length / 20000));
  const s = [];
  for (let i = 0; i < data.length; i += step) s.push(data[i]);
  s.sort((a, b) => a - b);
  return [s[Math.floor(s.length * 0.005)], s[Math.floor(s.length * 0.995)]];
}

self.onmessage = (e) => {
  const { id, w, h, data, pixelSize, segmenter, params } = e.data;
  try {
    const r = analyzeImage(makeImage(w, h, data), pixelSize, { segmenter, params });
    const [lo, hi] = displayRange(r.work.data);
    const raw = toBytes(r.work, lo, hi);
    const clean = toBytes(r.cleaned, lo, hi);
    const mask = Uint8Array.from(r.mask);
    const rawMask = Uint8Array.from(r.rawMask);
    self.postMessage(
      {
        id,
        ok: true,
        w: r.work.w,
        h: r.work.h,
        confluence: r.confluence,
        rawConfluence: r.rawConfluence,
        quality: r.quality,
        raw,
        clean,
        mask,
        rawMask,
      },
      [raw.buffer, clean.buffer, mask.buffer, rawMask.buffer],
    );
  } catch (err) {
    self.postMessage({ id, ok: false, error: String(err && err.message ? err.message : err) });
  }
};
