import { growthChart, intervalChart } from "./charts.js";
import { applyBatchUsability, DEFAULT_PARAMS, fitLogistic, logistic, timeToReach } from "./pipeline.js";
import { decodeTiff } from "./tiff.js";

const $ = (id) => document.getElementById(id);
const state = { frames: [], results: [], fit: null, sourceName: "" };

// ------------------------------------------------------------------ theme & tabs

function setTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  $("theme").textContent = theme === "dark" ? "Light mode" : "Dark mode";
  try {
    localStorage.setItem("pqc-theme", theme);
  } catch {
    /* storage unavailable: the choice just isn't remembered */
  }
}
let stored = null;
try {
  stored = localStorage.getItem("pqc-theme");
} catch {
  stored = null;
}
setTheme(stored || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
$("theme").addEventListener("click", () =>
  setTheme(document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark"),
);

const tabs = [$("tab-analyse"), $("tab-evidence")];
function selectTab(tab) {
  for (const t of tabs) {
    const on = t === tab;
    t.setAttribute("aria-selected", on);
    t.tabIndex = on ? 0 : -1;
    $(t.getAttribute("aria-controls")).hidden = !on;
  }
  if (tab.id === "tab-evidence") loadEvidence();
}
tabs.forEach((t, i) => {
  t.addEventListener("click", () => selectTab(t));
  t.addEventListener("keydown", (e) => {
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      const next = tabs[(i + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
      next.focus();
      selectTab(next);
    }
  });
});
if (location.hash === "#evidence") selectTab($("tab-evidence"));

// ------------------------------------------------------------------ decoding

async function decodeFile(name, buffer) {
  if (/\.tiff?$/i.test(name)) return decodeTiff(buffer);
  const bitmap = await createImageBitmap(new Blob([buffer]));
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const ctx = canvas.getContext("2d");
  ctx.drawImage(bitmap, 0, 0);
  const px = ctx.getImageData(0, 0, bitmap.width, bitmap.height).data;
  const data = new Float64Array(bitmap.width * bitmap.height);
  for (let i = 0; i < data.length; i++) data[i] = (px[4 * i] + px[4 * i + 1] + px[4 * i + 2]) / 3 / 255;
  return { w: bitmap.width, h: bitmap.height, data };
}

function setStatus(msg, isError = false) {
  const s = $("status");
  s.textContent = msg;
  s.classList.toggle("error", isError);
}

// ------------------------------------------------------------------ analysis

// A small pool of workers analyses several frames at once on separate CPU cores.
const POOL_SIZE = Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1));
const pool = [];
function getPool() {
  while (pool.length < POOL_SIZE) pool.push(new Worker(new URL("./worker.js", import.meta.url), { type: "module" }));
  return pool;
}

function runOn(w, frame, settings, id) {
  return new Promise((resolve, reject) => {
    const onMsg = (e) => {
      if (e.data.id !== id) return;
      w.removeEventListener("message", onMsg);
      e.data.ok ? resolve(e.data) : reject(new Error(e.data.error));
    };
    w.addEventListener("message", onMsg);
    const data = Float64Array.from(frame.img.data);
    w.postMessage({ id, w: frame.img.w, h: frame.img.h, data, ...settings }, [data.buffer]);
  });
}

async function runAll(frames, settings, token, onProgress) {
  const workers = getPool();
  const results = new Array(frames.length);
  let next = 0;
  let done = 0;
  await Promise.all(
    workers.map(async (w) => {
      while (next < frames.length) {
        const i = next++;
        results[i] = await runOn(w, frames[i], settings, `${token}-${i}`);
        onProgress(++done);
      }
    }),
  );
  return results;
}

function readSettings() {
  const pixelSize = Number($("pixel-size").value);
  if (!(pixelSize > 0)) throw new Error("Enter the pixel size of your images in micrometres per pixel.");
  return {
    pixelSize,
    interval: Math.max(0, Number($("interval").value) || 0),
    target: Math.min(99, Math.max(1, Number($("target").value) || 80)),
    segmenter: $("segmenter").value,
    params: { ...DEFAULT_PARAMS, method: $("method").value },
  };
}

let runToken = 0;
async function analyse() {
  if (!state.frames.length) return;
  let settings;
  try {
    settings = readSettings();
  } catch (err) {
    setStatus(err.message, true);
    return;
  }
  const token = ++runToken;
  $("results").style.opacity = state.results.length ? 0.5 : 1;
  let results;
  try {
    setStatus(`Analysing ${state.frames.length} frame${state.frames.length > 1 ? "s" : ""}…`);
    results = await runAll(state.frames, settings, token, (n) => {
      if (token === runToken) setStatus(`Analysed ${n} of ${state.frames.length} frames…`);
    });
  } catch (err) {
    setStatus(`Could not analyse an image: ${err.message}`, true);
    return;
  }
  if (token !== runToken) return; // settings changed mid-run; a newer run is going
  settings.usabilityMode = applyBatchUsability(results.map((r) => r.quality));
  state.results = results;
  state.settings = settings;
  const usable = results.map((r, i) => ({ t: i * settings.interval, y: 100 * r.confluence, ok: r.quality.usable }));
  const fitPts = usable.filter((p) => p.ok);
  const fit = settings.interval > 0 && fitPts.length >= 4 ? fitLogistic(fitPts.map((p) => p.t), fitPts.map((p) => p.y)) : null;
  state.fit = fit;
  render(settings);
  const flagged = results.filter((r) => !r.quality.usable).length;
  setStatus(`${results.length} frame${results.length > 1 ? "s" : ""} analysed${flagged ? `, ${flagged} flagged as unusable and left out of the growth curve` : ""}.`);
  $("results").style.opacity = 1;
}

// ------------------------------------------------------------------ rendering

function tile(label, value, note) {
  const d = document.createElement("div");
  d.className = "tile";
  for (const [cls, txt] of [["label", label], ["value", value], ["note", note]]) {
    if (!txt) continue;
    const e = document.createElement("div");
    e.className = cls;
    e.textContent = txt;
    d.appendChild(e);
  }
  return d;
}

function render(settings) {
  $("results").hidden = false;
  const { results, fit } = state;
  const last = results[results.length - 1];
  const tiles = $("tiles");
  tiles.replaceChildren();
  tiles.appendChild(
    tile("Confluence, latest frame", `${(100 * last.confluence).toFixed(1)}%`, `raw image: ${(100 * last.rawConfluence).toFixed(1)}%`),
  );
  const nUsable = results.filter((r) => r.quality.usable).length;
  const how =
    settings.usabilityMode === "batch"
      ? "each frame compared with the rest of this set"
      : "fewer than 5 frames: fixed LIVECell thresholds, which may not suit your microscope";
  tiles.appendChild(
    tile("Usable frames", `${nUsable} of ${results.length}`, `${nUsable < results.length ? "flagged frames are excluded from the curve" : "all passed the checks"}; ${how}`),
  );
  const tLast = (results.length - 1) * settings.interval;
  let forecast = null;
  if (fit) {
    const tT = timeToReach(fit, settings.target);
    forecast = tT;
    const label = `Time to ${settings.target}% confluence`;
    if (!Number.isFinite(tT)) tiles.appendChild(tile(label, "not reached", `curve levels off at ${fit.k.toFixed(0)}%`));
    else if (tT <= tLast) tiles.appendChild(tile(label, "reached", `at about ${tT.toFixed(0)} h`));
    else tiles.appendChild(tile(label, `${(tT - tLast).toFixed(0)} h`, "after the last frame (logistic forecast)"));
  } else {
    tiles.appendChild(tile("Growth forecast", "–", settings.interval > 0 ? "needs at least 4 usable frames" : "set the hours between frames"));
  }

  const points = results.map((r, i) => ({
    t: i * settings.interval,
    raw: 100 * r.rawConfluence,
    clean: 100 * r.confluence,
    usable: r.quality.usable,
    label: state.frames[i].name,
  }));
  const tMax = Math.max(tLast, Number.isFinite(forecast) ? forecast : 0) * 1.05;
  const curve = fit ? Array.from({ length: 80 }, (_, i) => ({ t: (i / 79) * tMax, y: logistic((i / 79) * tMax, fit.n0, fit.k, fit.r) })) : [];
  growthChart($("growth-chart"), points, fit ? { curve, target: settings.target, tTarget: forecast } : null);
  $("growth-sub").textContent = fit
    ? "Logistic growth curve fitted to the cleaned confluence of usable frames. Open dots are flagged frames."
    : "Add four or more frames with a time interval to fit a growth curve.";

  const slider = $("frame");
  slider.max = results.length - 1;
  slider.value = results.length - 1;
  drawFrame();
  renderTable(settings);
}

function paint(canvas, w, h, bytes, mask, color) {
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  const im = ctx.createImageData(w, h);
  for (let i = 0; i < w * h; i++) {
    im.data[4 * i] = im.data[4 * i + 1] = im.data[4 * i + 2] = bytes[i];
    im.data[4 * i + 3] = 255;
  }
  if (mask) {
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        if (!mask[i]) continue;
        const edge = x === 0 || y === 0 || x === w - 1 || y === h - 1 || !mask[i - 1] || !mask[i + 1] || !mask[i - w] || !mask[i + w];
        if (edge) [im.data[4 * i], im.data[4 * i + 1], im.data[4 * i + 2]] = color;
      }
  }
  ctx.putImageData(im, 0, 0);
}

function drawFrame() {
  const i = Number($("frame").value);
  const r = state.results[i];
  if (!r) return;
  const show = $("show-mask").checked;
  paint($("view-raw"), r.w, r.h, r.raw, show ? r.rawMask : null, [51, 140, 237]);
  paint($("view-clean"), r.w, r.h, r.clean, show ? r.mask : null, [231, 102, 36]);
  const q = r.quality;
  $("frame-label").textContent = `${state.frames[i].name} · raw ${(100 * r.rawConfluence).toFixed(1)}% → cleaned ${(100 * r.confluence).toFixed(1)}%${q.usable ? "" : ` · flagged: ${q.problems.join(", ")}`}`;
  $("clean-caption").textContent = `Cleaned (${$("method").selectedOptions[0].textContent.toLowerCase()})`;
}
$("frame").addEventListener("input", drawFrame);
$("show-mask").addEventListener("change", drawFrame);

function rowsForExport(settings) {
  return state.results.map((r, i) => ({
    file: state.frames[i].name,
    time_h: +(i * settings.interval).toFixed(3),
    usable: r.quality.usable,
    problems: r.quality.problems.join("; "),
    confluence_pct: +(100 * r.confluence).toFixed(2),
    raw_confluence_pct: +(100 * r.rawConfluence).toFixed(2),
    sharpness: +r.quality.sharpness.toFixed(5),
    illumination_unevenness: +r.quality.illumination_unevenness.toFixed(5),
    clipped_fraction: +r.quality.clipped_fraction.toFixed(5),
    dynamic_range: +r.quality.dynamic_range.toFixed(5),
  }));
}

function renderTable(settings) {
  const rows = rowsForExport(settings);
  const table = $("frames-table");
  table.replaceChildren();
  const head = table.createTHead().insertRow();
  for (const h of ["Frame", "Time (h)", "Confluence, cleaned", "Confluence, raw", "Sharpness", "Unevenness", "Status"]) {
    const th = document.createElement("th");
    th.textContent = h;
    head.appendChild(th);
  }
  const body = table.createTBody();
  for (const r of rows) {
    const tr = body.insertRow();
    const cells = [r.file, r.time_h.toFixed(1), `${r.confluence_pct.toFixed(1)}%`, `${r.raw_confluence_pct.toFixed(1)}%`, r.sharpness.toFixed(3), r.illumination_unevenness.toFixed(3)];
    for (const c of cells) tr.insertCell().textContent = c;
    const st = tr.insertCell();
    if (r.usable) {
      st.textContent = "usable";
      st.className = "ok";
    } else {
      const pill = document.createElement("span");
      pill.className = "pill";
      pill.textContent = r.problems;
      st.appendChild(pill);
    }
  }
}

function download(name, text, type) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
$("dl-csv").addEventListener("click", () => {
  const rows = rowsForExport(state.settings);
  const cols = Object.keys(rows[0]);
  const esc = (v) => (/[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
  download("phaseqc_frames.csv", [cols.join(","), ...rows.map((r) => cols.map((c) => esc(r[c])).join(","))].join("\n"), "text/csv");
});
$("dl-json").addEventListener("click", () => {
  const s = state.settings;
  const out = { tool: "phaseqc web", settings: s, frames: rowsForExport(s), growth_fit: state.fit };
  download("phaseqc_analysis.json", JSON.stringify(out, null, 2), "application/json");
});

// ------------------------------------------------------------------ inputs

async function loadFiles(files) {
  const list = [...files].sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
  if (!list.length) return;
  state.frames = [];
  for (const [i, f] of list.entries()) {
    setStatus(`Reading ${f.name} (${i + 1} of ${list.length})…`);
    try {
      state.frames.push({ name: f.name, img: await decodeFile(f.name, await f.arrayBuffer()) });
    } catch (err) {
      setStatus(`Could not read ${f.name}: ${err.message}`, true);
      return;
    }
  }
  analyse();
}
$("files").addEventListener("change", (e) => loadFiles(e.target.files));

async function loadSample(kind) {
  setStatus("Loading sample images…");
  try {
    const manifest = await (await fetch("samples/manifest.json")).json();
    const s = manifest[kind];
    $("pixel-size").value = s.pixel_size_um;
    $("interval").value = s.interval_h;
    state.frames = [];
    for (const name of s.files) {
      const buf = await (await fetch(`samples/${name}`)).arrayBuffer();
      state.frames.push({ name, img: await decodeFile(name, buf) });
    }
    analyse();
  } catch (err) {
    setStatus(`Could not load the sample: ${err.message}`, true);
  }
}
$("sample-series").addEventListener("click", () => loadSample("series"));
$("sample-halo").addEventListener("click", () => loadSample("halo"));

for (const id of ["pixel-size", "interval", "method", "segmenter", "target"])
  $(id).addEventListener("change", () => state.frames.length && analyse());

// A link such as ?sample=series opens straight into a sample analysis.
const requested = new URLSearchParams(location.search).get("sample");
if (requested === "series" || requested === "halo") loadSample(requested);

// ------------------------------------------------------------------ evidence

let evidenceLoaded = false;
async function loadEvidence() {
  if (evidenceLoaded) return;
  evidenceLoaded = true;
  try {
    const ev = await (await fetch("data/evidence.json")).json();
    renderEvidence(ev);
    $("evidence-status").textContent = "";
  } catch (err) {
    evidenceLoaded = false;
    $("evidence-status").textContent = `Could not load the results file: ${err.message}`;
  }
}

function addEl(parent, tag, txt, cls) {
  const e = document.createElement(tag);
  if (txt != null) e.textContent = txt;
  if (cls) e.className = cls;
  parent.appendChild(e);
  return e;
}

function tableFrom(parent, headers, rows) {
  const wrap = addEl(parent, "div", null, "table-wrap");
  const t = addEl(wrap, "table");
  const hr = t.createTHead().insertRow();
  for (const h of headers) addEl(hr, "th", h);
  const b = t.createTBody();
  for (const r of rows) {
    const tr = b.insertRow();
    for (const c of r) tr.insertCell().textContent = c;
  }
}

const ci = (v, d = 1) => (v ? `${v[0].toFixed(d)}${Number.isFinite(v[1]) ? ` [${v[1].toFixed(d)}, ${v[2].toFixed(d)}]` : ""}` : "–");

function renderEvidence(ev) {
  const root = $("evidence");
  root.replaceChildren();
  addEl(root, "p", ev.lede, "evidence-lede");
  for (const f of ev.findings || []) addEl(root, "p", f, "callout");

  const c1 = addEl(root, "section", null, "card");
  addEl(c1, "h2", "Confluence error, raw vs cleaned");
  addEl(c1, "p", "Mean absolute difference from the annotated confluence, in percentage points. Brackets: 95% confidence intervals that resample whole wells or images. The right-hand column is the change (negative = cleaning helped).", "card-sub");
  const chart = addEl(c1, "div", null, "chart");
  intervalChart(
    chart,
    ev.confluence.map((r) => ({ label: `${r.dataset_label} · ${r.segmenter_label}`, raw: r.raw_abs_error, clean: r.clean_abs_error })),
    { unit: "pp", title: "Confluence error by dataset and segmenter" },
  );
  tableFrom(
    c1,
    ["Dataset", "Segmenter", "Images (groups)", "Error raw (pp)", "Error cleaned (pp)", "Change (pp)", "Bias raw", "Bias cleaned", "Dice raw", "Dice cleaned"],
    ev.confluence.map((r) => [r.dataset_label, r.segmenter_label, `${r.n_images} (${r.n_groups})`, ci(r.raw_abs_error), ci(r.clean_abs_error), ci(r.delta_abs_error), ci(r.raw_bias), ci(r.clean_bias), ci(r.raw_dice, 2), ci(r.clean_dice, 2)]),
  );

  if (ev.ablation?.length) {
    const c = addEl(root, "section", null, "card");
    addEl(c, "h2", "Which part of the clean-up matters");
    addEl(c, "p", "Change in confluence error versus raw for each clean-up variant (pp, negative = better).", "card-sub");
    tableFrom(c, ["Dataset", "Segmenter", "Illumination only", "Halo removal only", "Restore (default)"], ev.ablation.map((r) => [r.dataset_label, r.segmenter_label, ci(r.flatfield), ci(r.dehalo), ci(r.restore)]));
  }

  if (ev.counts?.length) {
    const c = addEl(root, "section", null, "card");
    addEl(c, "h2", "Cell counts and growth (Cellpose)");
    addEl(c, "p", "Counts compared with an independent reference: fluorescent-nuclei counts for A172/A549 (LIVECell benchmark), manually boxed cells for L929.", "card-sub");
    tableFrom(
      c,
      ["Dataset", "Images (groups)", "Mean ref. count", "Abs. % error raw", "Abs. % error cleaned", "Bias % raw", "Bias % cleaned"],
      ev.counts.map((r) => [r.label, `${r.n_images} (${r.n_groups})`, r.ref_mean.toFixed(0), ci(r.raw_mape), ci(r.clean_mape), ci(r.raw_bias_pct), ci(r.clean_bias_pct)]),
    );
    if (ev.growth?.length) {
      addEl(c, "h3", "Doubling time");
      tableFrom(c, ["Dataset", "Wells", "Median |error| raw", "Median |error| cleaned"], ev.growth.map((g) => [g.label, String(g.n_wells), `${g.raw.toFixed(1)}%`, `${g.clean.toFixed(1)}%`]));
    }
  }

  if (ev.usability) {
    const c = addEl(root, "section", null, "card");
    addEl(c, "h2", "Usability checks on simulated defects (% of images flagged)");
    addEl(c, "p", ev.usability.note, "card-sub");
    const pct = (v) => `${v.toFixed(0)}%`;
    tableFrom(
      c,
      ["Defect", "Severity", "LIVECell, fixed", "LIVECell, batch", "Glioma, fixed", "Glioma, batch"],
      ev.usability.rows.map((r) => [r.defect, String(r.severity), pct(r.livecell_fixed_pct), pct(r.livecell_batch_pct), pct(r.glioma_fixed_pct), pct(r.glioma_batch_pct)]),
    );
  }

  if (ev.limitations?.length) {
    const c = addEl(root, "section", null, "card");
    addEl(c, "h2", "Limitations");
    const ul = addEl(c, "ul", null, "tight");
    for (const l of ev.limitations) addEl(ul, "li", l);
  }
  addEl(root, "p", `Generated ${ev.generated} by phaseqc ${ev.version}. Clean-up settings chosen on LIVECell validation only: ${JSON.stringify(ev.params)}.`, "hint");
}
