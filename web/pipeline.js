// phaseqc in the browser: a line-by-line port of the Python pipeline
// (phaseqc/cleanup.py, segment.py, usability.py, scale.py, metrics.py).
// Every image is a {w, h, data: Float64Array} in [0, 1]. Conventions match the
// Python libraries exactly where it matters (OpenCV kernel sizes and border
// rules, NumPy percentiles and histograms, scikit-image Otsu and size filters,
// SciPy FFT sizes), and web/tests/parity.mjs checks the outputs agree.

export const WORKING_UM_PER_PX = 1.243;

export const DEFAULT_PARAMS = Object.freeze({
  method: "restore",
  illumination_um: 80.0,
  halo_um: 6.0,
  strength: 1.0,
  smoothness: 0.01,
  iterations: 20,
  ridge: 1e-3,
});

// Fixed thresholds calibrated on LIVECell validation (usability.py). They do not
// transfer to other microscopes, so folders of 5+ frames use the batch rule.
export const DEFAULT_THRESHOLDS = Object.freeze({
  min_sharpness: 0.359,
  max_illumination_unevenness: 0.0067,
  max_clipped_fraction: 0.01,
  min_dynamic_range: 0.089,
});

const EPS = 1e-6;
const MIN_AREA_PX = 30;

// ------------------------------------------------------------------ basics

export function makeImage(w, h, data) {
  return { w, h, data: data ?? new Float64Array(w * h) };
}

export const umToPx = (um) => um / WORKING_UM_PER_PX;

function roundHalfEven(x) {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

/** NumPy-style percentile (linear interpolation) of several q at once. */
export function percentiles(data, qs) {
  const s = Float64Array.from(data).sort();
  const n = s.length;
  return qs.map((q) => {
    const pos = (q / 100) * (n - 1);
    const lo = Math.floor(pos);
    const hi = Math.min(lo + 1, n - 1);
    return s[lo] + (s[hi] - s[lo]) * (pos - lo);
  });
}

export function median(data) {
  return percentiles(data, [50])[0];
}

function mean(data) {
  let s = 0;
  for (let i = 0; i < data.length; i++) s += data[i];
  return s / data.length;
}

function std(data) {
  const m = mean(data);
  let s = 0;
  for (let i = 0; i < data.length; i++) s += (data[i] - m) ** 2;
  return Math.sqrt(s / data.length);
}

// ------------------------------------------------------------------ filtering

const REFLECT = 0; // OpenCV BORDER_REFLECT:     fedcba|abcdefgh
const REFLECT_101 = 1; // OpenCV BORDER_REFLECT_101: gfedcb|abcdefgh (default)

function borderIndex(p, len, type) {
  if (p >= 0 && p < len) return p;
  if (len === 1) return 0;
  const delta = type === REFLECT_101 ? 1 : 0;
  do {
    p = p < 0 ? -p - 1 + delta : len - 1 - (p - len) - delta;
  } while (p < 0 || p >= len);
  return p;
}

function gaussianKernel(sigma) {
  // OpenCV for float images: ksize = round(sigma * 8 + 1) | 1
  const ksize = Math.max(1, Math.round(sigma * 8 + 1) | 1);
  const half = (ksize - 1) / 2;
  const k = new Float64Array(ksize);
  let sum = 0;
  for (let i = 0; i < ksize; i++) {
    k[i] = Math.exp(-((i - half) ** 2) / (2 * sigma * sigma));
    sum += k[i];
  }
  for (let i = 0; i < ksize; i++) k[i] /= sum;
  return k;
}

function convolveSeparable(img, kx, ky, border) {
  const { w, h, data } = img;
  const tmp = new Float64Array(w * h);
  const out = new Float64Array(w * h);
  const rx = (kx.length - 1) / 2;
  const ry = (ky.length - 1) / 2;
  const colIdx = new Int32Array(w + 2 * rx);
  for (let i = 0; i < colIdx.length; i++) colIdx[i] = borderIndex(i - rx, w, border);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let k = 0; k < kx.length; k++) s += kx[k] * data[row + colIdx[x + k]];
      tmp[row + x] = s;
    }
  }
  const rowIdx = new Int32Array(h + 2 * ry);
  for (let i = 0; i < rowIdx.length; i++) rowIdx[i] = borderIndex(i - ry, h, border);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let k = 0; k < ky.length; k++) s += ky[k] * tmp[rowIdx[y + k] * w + x];
      out[y * w + x] = s;
    }
  }
  return makeImage(w, h, out);
}

function convolveLine1dFFT(src, n, kernel, border, out, scratch) {
  // Exact linear convolution of a border-extended line, done with an FFT:
  // the extension is as wide as the kernel radius, so no circular wrap reaches
  // the samples we keep, and the result equals the direct sum.
  const r = (kernel.length - 1) / 2;
  const { re, im, kRe, kIm, L } = scratch;
  re.fill(0);
  im.fill(0);
  for (let i = 0; i < n + 2 * r; i++) re[i] = src(borderIndex(i - r, n, border));
  fft1d(re, im, false);
  for (let i = 0; i < L; i++) {
    const a = re[i] * kRe[i] - im[i] * kIm[i];
    const b = re[i] * kIm[i] + im[i] * kRe[i];
    re[i] = a;
    im[i] = b;
  }
  fft1d(re, im, true);
  for (let i = 0; i < n; i++) out(i, re[i + 2 * r] / L);
}

function fftScratch(n, kernel) {
  const L = nextFastLen(n + 2 * kernel.length);
  const kRe = new Float64Array(L);
  const kIm = new Float64Array(L);
  for (let i = 0; i < kernel.length; i++) kRe[i] = kernel[i];
  fft1d(kRe, kIm, false);
  return { L, kRe, kIm, re: new Float64Array(L), im: new Float64Array(L) };
}

function gaussianBlurFFT(img, kernel, border) {
  const { w, h, data } = img;
  const tmp = new Float64Array(w * h);
  const out = new Float64Array(w * h);
  const sx = fftScratch(w, kernel);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    convolveLine1dFFT((i) => data[row + i], w, kernel, border, (i, v) => (tmp[row + i] = v), sx);
  }
  const sy = fftScratch(h, kernel);
  for (let x = 0; x < w; x++) convolveLine1dFFT((i) => tmp[i * w + x], h, kernel, border, (i, v) => (out[i * w + x] = v), sy);
  return makeImage(w, h, out);
}

export function gaussianBlur(img, sigma, border = REFLECT_101) {
  const k = gaussianKernel(sigma);
  // Wide kernels (illumination estimates) are far cheaper through the FFT; same result.
  if (k.length > 61) return gaussianBlurFFT(img, k, border);
  return convolveSeparable(img, k, k, border);
}

function laplacian3(img) {
  // OpenCV Laplacian, ksize=3: [[2,0,2],[0,-8,0],[2,0,2]], BORDER_REFLECT_101
  const { w, h, data } = img;
  const out = new Float64Array(w * h);
  const at = (x, y) => data[borderIndex(y, h, REFLECT_101) * w + borderIndex(x, w, REFLECT_101)];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      out[y * w + x] =
        2 * (at(x - 1, y - 1) + at(x + 1, y - 1) + at(x - 1, y + 1) + at(x + 1, y + 1)) - 8 * at(x, y);
    }
  }
  return makeImage(w, h, out);
}

// ------------------------------------------------------------------ resampling

function areaWeights(srcLen, dstLen) {
  // For shrinking: each output pixel averages the source pixels it covers, by overlap.
  const scale = srcLen / dstLen;
  const tab = [];
  for (let d = 0; d < dstLen; d++) {
    const start = d * scale;
    const end = start + scale;
    const items = [];
    for (let s = Math.floor(start); s < Math.ceil(end - 1e-12); s++) {
      const overlap = Math.min(end, s + 1) - Math.max(start, s);
      if (overlap > 1e-12) items.push([Math.min(s, srcLen - 1), overlap / scale]);
    }
    tab.push(items);
  }
  return tab;
}

function linearWeights(srcLen, dstLen) {
  const scale = srcLen / dstLen;
  const tab = [];
  for (let d = 0; d < dstLen; d++) {
    let f = (d + 0.5) * scale - 0.5;
    let i = Math.floor(f);
    let t = f - i;
    if (i < 0) {
      i = 0;
      t = 0;
    }
    if (i >= srcLen - 1) {
      i = srcLen - 1;
      t = 0;
    }
    tab.push(t === 0 ? [[i, 1]] : [[i, 1 - t], [i + 1, t]]);
  }
  return tab;
}

function resizeSeparable(img, dw, dh, tabX, tabY) {
  const { w, h, data } = img;
  const tmp = new Float64Array(dw * h);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < dw; x++) {
      let s = 0;
      for (const [sx, wt] of tabX[x]) s += wt * data[y * w + sx];
      tmp[y * dw + x] = s;
    }
  const out = new Float64Array(dw * dh);
  for (let y = 0; y < dh; y++)
    for (let x = 0; x < dw; x++) {
      let s = 0;
      for (const [sy, wt] of tabY[y]) s += wt * tmp[sy * dw + x];
      out[y * dw + x] = s;
    }
  return makeImage(dw, dh, out);
}

export function toWorkingScale(img, pixelSizeUm) {
  if (!(pixelSizeUm > 0)) throw new Error("pixel size must be positive");
  const f = pixelSizeUm / WORKING_UM_PER_PX;
  if (Math.abs(f - 1) < 1e-3) return img;
  const dw = Math.max(1, roundHalfEven(img.w * f));
  const dh = Math.max(1, roundHalfEven(img.h * f));
  const tab = f < 1 ? areaWeights : linearWeights;
  return resizeSeparable(img, dw, dh, tab(img.w, dw), tab(img.h, dh));
}

// ------------------------------------------------------------------ clean-up

/** Grey level of empty substrate: peak of the histogram of a lightly smoothed image. */
export function backgroundLevel(img) {
  const smooth = gaussianBlur(img, 2.0).data;
  const [lo, hi] = percentiles(smooth, [0.5, 99.5]);
  if (hi - lo < EPS) return median(smooth);
  const bins = 128;
  const hist = new Float64Array(bins);
  for (let i = 0; i < smooth.length; i++) {
    const v = smooth[i];
    if (v < lo || v > hi) continue;
    let b = Math.floor(((v - lo) / (hi - lo)) * bins);
    if (b === bins) b = bins - 1;
    hist[b]++;
  }
  let best = 0;
  let bestVal = -1;
  for (let i = 0; i < bins; i++) {
    let s = 0;
    for (let j = i - 2; j <= i + 2; j++) if (j >= 0 && j < bins) s += hist[j];
    s /= 5;
    if (s > bestVal) {
      bestVal = s;
      best = i;
    }
  }
  const width = (hi - lo) / bins;
  return lo + (best + 0.5) * width;
}

export function flattenIllumination(img, sigmaPx) {
  if (sigmaPx <= 0) return makeImage(img.w, img.h, Float64Array.from(img.data));
  const bg = gaussianBlur(img, sigmaPx, REFLECT).data;
  const med = median(bg);
  const out = new Float64Array(img.data.length);
  for (let i = 0; i < out.length; i++) out[i] = (img.data[i] / Math.max(bg[i], EPS)) * med;
  return makeImage(img.w, img.h, out);
}

export function suppressHalo(img, sigmaPx, strength) {
  const fine = gaussianBlur(img, 1.0, REFLECT).data;
  const coarse = gaussianBlur(img, Math.max(sigmaPx, 1.5), REFLECT).data;
  const out = new Float64Array(img.data.length);
  for (let i = 0; i < out.length; i++) out[i] = img.data[i] - strength * Math.max(fine[i] - coarse[i], 0);
  return makeImage(img.w, img.h, out);
}

// --- FFT for 2,3,5-smooth sizes (SciPy's next_fast_len(real=True) sizes)

export function nextFastLen(n) {
  for (let m = n; ; m++) {
    let k = m;
    for (const p of [2, 3, 5]) while (k % p === 0) k /= p;
    if (k === 1) return m;
  }
}

// Mixed-radix FFT for n = 2^a 3^b 5^c: recursive decimation in time that reads
// the input with a stride (no copying) and uses a cached twiddle table, so no
// trigonometry runs inside the loops.
const fftPlans = new Map();
function fftPlan(n) {
  let plan = fftPlans.get(n);
  if (!plan) {
    const cos = new Float64Array(n);
    const sin = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      cos[i] = Math.cos((2 * Math.PI * i) / n);
      sin[i] = Math.sin((2 * Math.PI * i) / n);
    }
    plan = { cos, sin, outRe: new Float64Array(n), outIm: new Float64Array(n), tRe: new Float64Array(5), tIm: new Float64Array(5) };
    fftPlans.set(n, plan);
  }
  return plan;
}

function fftRec(inRe, inIm, inOff, stride, n, outRe, outIm, outOff, plan, N, sign) {
  if (n === 1) {
    outRe[outOff] = inRe[inOff];
    outIm[outOff] = inIm[inOff];
    return;
  }
  const p = n % 2 === 0 ? 2 : n % 3 === 0 ? 3 : 5;
  const m = n / p;
  for (let r = 0; r < p; r++) fftRec(inRe, inIm, inOff + r * stride, stride * p, m, outRe, outIm, outOff + r * m, plan, N, sign);
  const { cos, sin, tRe, tIm } = plan;
  const step = N / n; // twiddle W_n^j = table[j * step]
  if (p === 2) {
    // Radix-2 butterfly: the most common stage, without the general loops.
    for (let k = 0; k < m; k++) {
      const idx = k * step;
      const c = cos[idx];
      const s = sign * sin[idx];
      const a = outOff + k;
      const b = a + m;
      const br = outRe[b] * c - outIm[b] * s;
      const bi = outRe[b] * s + outIm[b] * c;
      const ar = outRe[a];
      const ai = outIm[a];
      outRe[a] = ar + br;
      outIm[a] = ai + bi;
      outRe[b] = ar - br;
      outIm[b] = ai - bi;
    }
    return;
  }
  for (let k = 0; k < m; k++) {
    for (let r = 0; r < p; r++) {
      const idx = ((r * k) % n) * step;
      const c = cos[idx];
      const s = sign * sin[idx];
      const xr = outRe[outOff + r * m + k];
      const xi = outIm[outOff + r * m + k];
      tRe[r] = xr * c - xi * s;
      tIm[r] = xr * s + xi * c;
    }
    for (let q = 0; q < p; q++) {
      let sr = 0;
      let si = 0;
      for (let r = 0; r < p; r++) {
        const idx = ((r * q * m) % n) * step; // W_p^(rq) = W_n^(rqm)
        const c = cos[idx];
        const s = sign * sin[idx];
        sr += tRe[r] * c - tIm[r] * s;
        si += tRe[r] * s + tIm[r] * c;
      }
      outRe[outOff + k + q * m] = sr;
      outIm[outOff + k + q * m] = si;
    }
  }
}

function fft1d(re, im, inverse) {
  const n = re.length;
  if (n === 1) return;
  const plan = fftPlan(n);
  fftRec(re, im, 0, 1, n, plan.outRe, plan.outIm, 0, plan, n, inverse ? 1 : -1);
  re.set(plan.outRe);
  im.set(plan.outIm);
}

const fftfreq = (n) => Float64Array.from({ length: n }, (_, i) => (i < Math.ceil(n / 2) ? i : i - n) / n);

// Real 2-D FFT (like numpy/scipy rfft2): the spectrum of a real W x H image is
// stored as H rows of C = W/2+1 complex values. Rows are transformed two at a
// time (row y as the real part, row y+1 as the imaginary part), and only the
// C non-redundant columns are transformed, which halves the work.
function rfft2d(a, W, H, outRe, outIm) {
  const C = (W >> 1) + 1;
  const zr = new Float64Array(W);
  const zi = new Float64Array(W);
  for (let y = 0; y < H; y += 2) {
    const two = y + 1 < H;
    for (let x = 0; x < W; x++) {
      zr[x] = a[y * W + x];
      zi[x] = two ? a[(y + 1) * W + x] : 0;
    }
    fft1d(zr, zi, false);
    for (let k = 0; k < C; k++) {
      const j = (W - k) % W;
      // A = (Z[k] + conj Z[W-k]) / 2 ; B = (Z[k] - conj Z[W-k]) / (2i)
      outRe[y * C + k] = (zr[k] + zr[j]) / 2;
      outIm[y * C + k] = (zi[k] - zi[j]) / 2;
      if (two) {
        outRe[(y + 1) * C + k] = (zi[k] + zi[j]) / 2;
        outIm[(y + 1) * C + k] = (zr[j] - zr[k]) / 2;
      }
    }
  }
  const cr = new Float64Array(H);
  const ci = new Float64Array(H);
  for (let k = 0; k < C; k++) {
    for (let y = 0; y < H; y++) {
      cr[y] = outRe[y * C + k];
      ci[y] = outIm[y * C + k];
    }
    fft1d(cr, ci, false);
    for (let y = 0; y < H; y++) {
      outRe[y * C + k] = cr[y];
      outIm[y * C + k] = ci[y];
    }
  }
}

/** Inverse of rfft2d; the half-spectrum is consumed (overwritten). */
function irfft2d(sRe, sIm, W, H, out) {
  const C = (W >> 1) + 1;
  const cr = new Float64Array(H);
  const ci = new Float64Array(H);
  for (let k = 0; k < C; k++) {
    for (let y = 0; y < H; y++) {
      cr[y] = sRe[y * C + k];
      ci[y] = sIm[y * C + k];
    }
    fft1d(cr, ci, true);
    for (let y = 0; y < H; y++) {
      sRe[y * C + k] = cr[y];
      sIm[y * C + k] = ci[y];
    }
  }
  const zr = new Float64Array(W);
  const zi = new Float64Array(W);
  for (let y = 0; y < H; y += 2) {
    const two = y + 1 < H;
    for (let k = 0; k < W; k++) {
      // Full row spectra from the half (Hermitian symmetry), then Z = A + i B.
      const conj = k >= C;
      const kk = conj ? W - k : k;
      const ar = sRe[y * C + kk];
      const ai = conj ? -sIm[y * C + kk] : sIm[y * C + kk];
      let br = 0;
      let bi = 0;
      if (two) {
        br = sRe[(y + 1) * C + kk];
        bi = conj ? -sIm[(y + 1) * C + kk] : sIm[(y + 1) * C + kk];
      }
      zr[k] = ar - bi;
      zi[k] = ai + br;
    }
    fft1d(zr, zi, true);
    for (let x = 0; x < W; x++) {
      out[y * W + x] = zr[x] / (W * H);
      if (two) out[(y + 1) * W + x] = zi[x] / (W * H);
    }
  }
}

/** Non-negative, smooth inverse of the phase-contrast high-pass (see cleanup.py). */
export function restoreThickness(img, sigmaPx, smoothness, iterations = 20, ridge = 0, delta = 1e-3) {
  const bgl = backgroundLevel(img);
  const pad = Math.ceil(4 * sigmaPx) + 16;
  const H = nextFastLen(img.h + 2 * pad);
  const W = nextFastLen(img.w + 2 * pad);
  const n = W * H;
  const dp = new Float64Array(n);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const sy = borderIndex(y - pad, img.h, REFLECT_101);
      const sx = borderIndex(x - pad, img.w, REFLECT_101);
      dp[y * W + x] = bgl - img.data[sy * img.w + sx];
    }
  const C = (W >> 1) + 1; // half-spectrum width, as in rfft2
  const m = H * C;
  const fy = fftfreq(H);
  const kHat = new Float64Array(m);
  const stepA = new Float64Array(m);
  const hScale = new Float64Array(m);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < C; x++) {
      const k2 = (x / W) ** 2 + fy[y] ** 2;
      const kh = Math.exp(-2 * (Math.PI * sigmaPx) ** 2 * k2);
      const h = 1 - kh;
      const a = h * h + smoothness * 4 * Math.PI ** 2 * k2 + ridge;
      const p = 1 / (a + delta);
      kHat[y * C + x] = kh;
      stepA[y * C + x] = p * a;
      hScale[y * C + x] = p * h;
    }
  const dRe = new Float64Array(m);
  const dIm = new Float64Array(m);
  rfft2d(dp, W, H, dRe, dIm);
  for (let i = 0; i < m; i++) {
    dRe[i] *= hScale[i];
    dIm[i] *= hScale[i];
  }
  const f = new Float64Array(n);
  const step = new Float64Array(n);
  const re = new Float64Array(m);
  const im = new Float64Array(m);
  for (let it = 0; it < iterations; it++) {
    rfft2d(f, W, H, re, im);
    for (let i = 0; i < m; i++) {
      re[i] = stepA[i] * re[i] - dRe[i];
      im[i] = stepA[i] * im[i] - dIm[i];
    }
    irfft2d(re, im, W, H, step);
    for (let i = 0; i < n; i++) f[i] = Math.max(f[i] - step[i], 0);
  }
  rfft2d(f, W, H, re, im);
  for (let i = 0; i < m; i++) {
    re[i] *= kHat[i];
    im[i] *= kHat[i];
  }
  const kfFull = new Float64Array(n);
  irfft2d(re, im, W, H, kfFull);
  const thick = makeImage(img.w, img.h);
  const kf = makeImage(img.w, img.h);
  for (let y = 0; y < img.h; y++)
    for (let x = 0; x < img.w; x++) {
      thick.data[y * img.w + x] = f[(y + pad) * W + x + pad];
      kf.data[y * img.w + x] = kfFull[(y + pad) * W + x + pad];
    }
  const offset = backgroundLevel(kf);
  for (let i = 0; i < kf.data.length; i++) {
    kf.data[i] -= offset;
    thick.data[i] = Math.max(thick.data[i] - offset, 0);
  }
  return { thickness: thick, subtracted: kf };
}

export function clean(img, params = DEFAULT_PARAMS) {
  const p = { ...DEFAULT_PARAMS, ...params };
  let out;
  let thickness = null;
  if (p.method === "none") {
    out = Float64Array.from(img.data);
  } else {
    const flat = flattenIllumination(img, umToPx(p.illumination_um));
    if (p.method === "flatfield") out = flat.data;
    else if (p.method === "dehalo") out = suppressHalo(flat, umToPx(p.halo_um), p.strength).data;
    else if (p.method === "restore") {
      const r = restoreThickness(flat, umToPx(p.halo_um), p.smoothness, p.iterations, p.ridge);
      thickness = r.thickness;
      out = new Float64Array(flat.data.length);
      for (let i = 0; i < out.length; i++) out[i] = flat.data[i] - r.subtracted.data[i];
    } else throw new Error(`unknown method ${p.method}`);
  }
  for (let i = 0; i < out.length; i++) out[i] = Math.min(1, Math.max(0, out[i]));
  return { out: makeImage(img.w, img.h, out), thickness };
}

// ------------------------------------------------------------------ segmentation

function labelComponents(mask, w, h) {
  // 4-connected labelling (scikit-image connectivity=1 in 2-D); returns sizes per label.
  const labels = new Int32Array(w * h);
  const sizes = [0];
  const stack = [];
  let next = 1;
  for (let i = 0; i < w * h; i++) {
    if (!mask[i] || labels[i]) continue;
    labels[i] = next;
    let size = 0;
    stack.push(i);
    while (stack.length) {
      const j = stack.pop();
      size++;
      const x = j % w;
      const y = (j - x) / w;
      if (x > 0 && mask[j - 1] && !labels[j - 1]) (labels[j - 1] = next), stack.push(j - 1);
      if (x < w - 1 && mask[j + 1] && !labels[j + 1]) (labels[j + 1] = next), stack.push(j + 1);
      if (y > 0 && mask[j - w] && !labels[j - w]) (labels[j - w] = next), stack.push(j - w);
      if (y < h - 1 && mask[j + w] && !labels[j + w]) (labels[j + w] = next), stack.push(j + w);
    }
    sizes.push(size);
    next++;
  }
  return { labels, sizes };
}

function removeSmall(mask, w, h, maxSize) {
  const { labels, sizes } = labelComponents(mask, w, h);
  const out = new Uint8Array(w * h);
  for (let i = 0; i < out.length; i++) out[i] = mask[i] && sizes[labels[i]] > maxSize ? 1 : 0;
  return out;
}

function tidy(mask, w, h, minArea = MIN_AREA_PX) {
  const inv = new Uint8Array(w * h);
  for (let i = 0; i < inv.length; i++) inv[i] = mask[i] ? 0 : 1;
  const keptBg = removeSmall(inv, w, h, minArea * 4); // remove_small_holes
  const filled = new Uint8Array(w * h);
  for (let i = 0; i < filled.length; i++) filled[i] = keptBg[i] ? 0 : 1;
  return removeSmall(filled, w, h, minArea); // remove_small_objects
}

/** scikit-image threshold_otsu (256-bin histogram over the image range). */
export function otsu(data) {
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of data) {
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  const bins = 256;
  const hist = new Float64Array(bins);
  const width = (hi - lo) / bins;
  for (const v of data) {
    let b = Math.floor((v - lo) / width);
    if (b >= bins) b = bins - 1;
    hist[b]++;
  }
  const centers = Float64Array.from({ length: bins }, (_, i) => lo + (i + 0.5) * width);
  const w1 = new Float64Array(bins);
  const m1 = new Float64Array(bins);
  let cw = 0;
  let cm = 0;
  for (let i = 0; i < bins; i++) {
    cw += hist[i];
    cm += hist[i] * centers[i];
    w1[i] = cw;
    m1[i] = cm / cw;
  }
  const w2 = new Float64Array(bins);
  const m2 = new Float64Array(bins);
  cw = 0;
  cm = 0;
  for (let i = bins - 1; i >= 0; i--) {
    cw += hist[i];
    cm += hist[i] * centers[i];
    w2[i] = cw;
    m2[i] = cm / cw;
  }
  let best = 0;
  let bestVar = -1;
  for (let i = 0; i < bins - 1; i++) {
    const v = w1[i] * w2[i + 1] * (m1[i] - m2[i + 1]) ** 2;
    if (v > bestVar) {
      bestVar = v;
      best = i;
    }
  }
  return centers[best];
}

export function segmentThreshold(img, smoothSigma = 2.0) {
  const bg = backgroundLevel(img);
  const dev = makeImage(img.w, img.h, img.data.map((v) => Math.abs(v - bg)));
  const s = gaussianBlur(dev, smoothSigma).data;
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of s) {
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  if (hi - lo < EPS) return new Uint8Array(img.w * img.h);
  const t = otsu(s);
  return tidy(Uint8Array.from(s, (v) => (v > t ? 1 : 0)), img.w, img.h);
}

export function segmentLocalContrast(img, sigma = 1.4, epsilon = 0.06) {
  const m = gaussianBlur(img, sigma).data;
  const sq = gaussianBlur(makeImage(img.w, img.h, img.data.map((v) => v * v)), sigma).data;
  const mask = new Uint8Array(img.w * img.h);
  for (let i = 0; i < mask.length; i++) {
    const sd = Math.sqrt(Math.max(sq[i] - m[i] * m[i], 0));
    mask[i] = sd / Math.max(m[i], EPS) > epsilon ? 1 : 0;
  }
  return tidy(mask, img.w, img.h);
}

/** Local contrast with epsilon calibrated on LIVECell validation (segment.py CALIBRATED_LOCAL_CONTRAST). */
export function segmentLocalContrastCalibrated(img) {
  return segmentLocalContrast(img, 1.4, 0.03);
}
export const SEGMENTERS = {
  local_contrast_calibrated: segmentLocalContrastCalibrated,
  local_contrast: segmentLocalContrast,
  threshold: segmentThreshold,
};

export function confluence(mask) {
  let s = 0;
  for (let i = 0; i < mask.length; i++) s += mask[i];
  return s / mask.length;
}

// ------------------------------------------------------------------ usability

export function usabilityScores(img) {
  const [p1, p99] = percentiles(img.data, [1, 99]);
  const dyn = p99 - p1;
  const lap = laplacian3(gaussianBlur(img, 0.7)).data;
  const sharp = std(lap) / Math.max(dyn, EPS);
  const bg = gaussianBlur(img, umToPx(80), REFLECT);
  const m = 8;
  let inner = bg.data;
  if (Math.min(img.w, img.h) > 4 * m) {
    inner = new Float64Array((img.w - 2 * m) * (img.h - 2 * m));
    let k = 0;
    for (let y = m; y < img.h - m; y++) for (let x = m; x < img.w - m; x++) inner[k++] = bg.data[y * img.w + x];
  }
  const uneven = std(inner) / Math.max(mean(inner), EPS);
  let lo = 0;
  let hiN = 0;
  let mn = Infinity;
  let mx = -Infinity;
  for (const v of img.data) {
    if (v <= 0) lo++;
    if (v >= 1) hiN++;
    if (v < mn) mn = v;
    if (v > mx) mx = v;
  }
  const clipped = mn <= 0 || mx >= 1 ? (lo + hiN) / img.data.length : 0;
  return { sharpness: sharp, illumination_unevenness: uneven, clipped_fraction: clipped, dynamic_range: dyn };
}

const PROBLEM_TEXT = {
  sharpness: "out of focus",
  illumination_unevenness: "uneven illumination",
  clipped_fraction: "over- or under-exposed",
  dynamic_range: "very low contrast",
};

export function thresholdProblems(s, t = DEFAULT_THRESHOLDS) {
  const problems = [];
  if (s.sharpness < t.min_sharpness) problems.push(PROBLEM_TEXT.sharpness);
  if (s.illumination_unevenness > t.max_illumination_unevenness) problems.push(PROBLEM_TEXT.illumination_unevenness);
  if (s.clipped_fraction > t.max_clipped_fraction) problems.push(PROBLEM_TEXT.clipped_fraction);
  if (s.dynamic_range < t.min_dynamic_range) problems.push(PROBLEM_TEXT.dynamic_range);
  return problems;
}

export function usabilityCheck(img, t = DEFAULT_THRESHOLDS) {
  const s = usabilityScores(img);
  const problems = thresholdProblems(s, t);
  return { ...s, usable: problems.length === 0, problems };
}

// Batch comparison (usability.py batch_reference / batch_problems): each frame
// against the median and MAD of its own folder, on log scores; modified z beyond 3.5 is flagged.
const BATCH_SCORES = { sharpness: -1, illumination_unevenness: 1, dynamic_range: -1 };
export const BATCH_Z = 3.5;
const BATCH_LOG_FLOOR = 0.05;
export const MIN_BATCH = 5;

const logScore = (x) => Math.log(Math.max(x, EPS));

export function batchProblems(scoreRows, maxClipped = DEFAULT_THRESHOLDS.max_clipped_fraction) {
  if (scoreRows.length < MIN_BATCH) throw new Error(`batch comparison needs at least ${MIN_BATCH} images`);
  const ref = {};
  for (const k of Object.keys(BATCH_SCORES)) {
    const v = scoreRows.map((r) => logScore(r[k]));
    const med = median(v);
    const mad = median(v.map((x) => Math.abs(x - med)));
    ref[k] = [med, Math.max(mad, BATCH_LOG_FLOOR)];
  }
  return scoreRows.map((s) => {
    const flagged = new Set();
    for (const [k, sign] of Object.entries(BATCH_SCORES)) {
      const [med, mad] = ref[k];
      if ((sign * 0.6745 * (logScore(s[k]) - med)) / mad > BATCH_Z) flagged.add(k);
    }
    if (s.clipped_fraction > maxClipped) flagged.add("clipped_fraction");
    return Object.keys(PROBLEM_TEXT).filter((k) => flagged.has(k)).map((k) => PROBLEM_TEXT[k]);
  });
}

/** Replace each result's quality flags with the batch rule when there are enough frames. */
export function applyBatchUsability(qualities) {
  if (qualities.length < MIN_BATCH) return "fixed";
  const probs = batchProblems(qualities);
  qualities.forEach((q, i) => {
    q.problems = probs[i];
    q.usable = probs[i].length === 0;
  });
  return "batch";
}

// ------------------------------------------------------------------ growth curves

export const logistic = (t, n0, k, r) => k / (1 + (k / n0 - 1) * Math.exp(-r * t));

/** Least-squares logistic fit (Levenberg-Marquardt on log-parameters); null if it fails. */
export function fitLogistic(times, values) {
  const pts = times.map((t, i) => [t, values[i]]).filter(([, v]) => Number.isFinite(v) && v > 0);
  if (pts.length < 4) return null;
  const ys = pts.map((p) => p[1]);
  let theta = [Math.log(Math.max(ys[0], 1e-3)), Math.log(Math.max(...ys) * 1.1), Math.log(0.05)];
  const model = (th, t) => logistic(t, Math.exp(th[0]), Math.exp(th[1]), Math.exp(th[2]));
  const sse = (th) => pts.reduce((s, [t, y]) => s + (model(th, t) - y) ** 2, 0);
  let lambda = 1e-2;
  let cur = sse(theta);
  for (let it = 0; it < 300; it++) {
    const J = [];
    const res = [];
    for (const [t, y] of pts) {
      const base = model(theta, t);
      res.push(y - base);
      J.push(
        theta.map((_, j) => {
          const th2 = theta.slice();
          th2[j] += 1e-6;
          return (model(th2, t) - base) / 1e-6;
        }),
      );
    }
    const A = [0, 1, 2].map((i) => [0, 1, 2].map((j) => J.reduce((s, row) => s + row[i] * row[j], 0)));
    const g = [0, 1, 2].map((i) => J.reduce((s, row, k) => s + row[i] * res[k], 0));
    for (let i = 0; i < 3; i++) A[i][i] *= 1 + lambda;
    const step = solve3(A, g);
    if (!step) break;
    const cand = theta.map((v, i) => v + step[i]);
    cand[2] = Math.min(cand[2], Math.log(5));
    const c = sse(cand);
    if (c < cur) {
      theta = cand;
      lambda = Math.max(lambda / 3, 1e-9);
      if (cur - c < 1e-12 * (1 + cur)) {
        cur = c;
        break;
      }
      cur = c;
    } else lambda *= 4;
  }
  const [n0, k, r] = theta.map(Math.exp);
  return Number.isFinite(n0 + k + r) ? { n0, k, r } : null;
}

function solve3(A, b) {
  const M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < 3; c++) {
    let p = c;
    for (let r = c + 1; r < 3; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    if (Math.abs(M[p][c]) < 1e-15) return null;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < 3; r++) {
      if (r === c) continue;
      const f = M[r][c] / M[c][c];
      for (let k = c; k < 4; k++) M[r][k] -= f * M[c][k];
    }
  }
  return M.map((row, i) => row[3] / M[i][i]);
}

export function timeToReach(fit, target) {
  const { n0, k, r } = fit;
  if (target >= k) return Infinity;
  if (target <= n0) return 0;
  return Math.log((k / n0 - 1) / (k / target - 1)) / r;
}

// ------------------------------------------------------------------ one-call analysis

/** Analyse one grey [0,1] image the way `phaseqc analyze` does. */
export function analyzeImage(img, pixelSizeUm, { segmenter = "local_contrast_calibrated", params = DEFAULT_PARAMS, thresholds = DEFAULT_THRESHOLDS } = {}) {
  const work = toWorkingScale(img, pixelSizeUm);
  const quality = usabilityCheck(work, thresholds);
  const { out } = clean(work, params);
  const mask = SEGMENTERS[segmenter](out);
  const rawMask = SEGMENTERS[segmenter](work);
  return { work, cleaned: out, mask, rawMask, quality, confluence: confluence(mask), rawConfluence: confluence(rawMask) };
}
