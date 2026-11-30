// Small SVG charts drawn by hand: no third-party code runs on this page.
// Series colours come from CSS variables (--series-1 raw, --series-2 cleaned).
// Raw marks are open rings and cleaned marks are filled dots, so identity never
// rests on colour alone; every chart also has a legend and a table elsewhere.

const NS = "http://www.w3.org/2000/svg";
const tooltip = () => document.getElementById("tooltip");

function el(name, attrs = {}, parent) {
  const n = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (parent) parent.appendChild(n);
  return n;
}

function text(parent, x, y, str, attrs = {}) {
  const t = el("text", { x, y, fill: "var(--text-2)", "font-size": 12, ...attrs }, parent);
  t.textContent = str;
  return t;
}

function niceTicks(lo, hi, count = 5) {
  const span = hi - lo || 1;
  const step0 = span / count;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= count + 0.5);
  const ticks = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) ticks.push(+v.toFixed(10));
  return ticks;
}

function showTip(evt, title, rows) {
  const tip = tooltip();
  tip.replaceChildren();
  const h = document.createElement("div");
  h.className = "tt-title";
  h.textContent = title;
  tip.appendChild(h);
  for (const r of rows) {
    const row = document.createElement("div");
    row.className = "tt-row";
    const key = document.createElementNS(NS, "svg");
    key.setAttribute("width", 14);
    key.setAttribute("height", 8);
    el("line", { x1: 1, x2: 13, y1: 4, y2: 4, stroke: r.color, "stroke-width": 2, "stroke-linecap": "round" }, key);
    const v = document.createElement("strong");
    v.textContent = r.value;
    const l = document.createElement("span");
    l.textContent = r.label;
    row.append(key, v, l);
    tip.appendChild(row);
  }
  tip.hidden = false;
  const pad = 14;
  const { innerWidth: W, innerHeight: H } = window;
  const rect = tip.getBoundingClientRect();
  let x = evt.clientX + pad;
  let y = evt.clientY + pad;
  if (x + rect.width > W - 8) x = evt.clientX - rect.width - pad;
  if (y + rect.height > H - 8) y = evt.clientY - rect.height - pad;
  tip.style.left = `${Math.max(8, x)}px`;
  tip.style.top = `${Math.max(8, y)}px`;
}
const hideTip = () => (tooltip().hidden = true);

function legend(container, items) {
  const lg = document.createElement("div");
  lg.className = "legend";
  for (const it of items) {
    const s = document.createElement("span");
    s.className = "lg-item";
    const sw = document.createElementNS(NS, "svg");
    sw.setAttribute("width", 16);
    sw.setAttribute("height", 10);
    if (it.kind === "line") el("line", { x1: 1, x2: 15, y1: 5, y2: 5, stroke: it.color, "stroke-width": 2, "stroke-linecap": "round" }, sw);
    else if (it.kind === "ring") el("circle", { cx: 8, cy: 5, r: 3.5, fill: "var(--surface)", stroke: it.color, "stroke-width": 2 }, sw);
    else el("circle", { cx: 8, cy: 5, r: 4, fill: it.color }, sw);
    s.append(sw, document.createTextNode(it.label));
    lg.appendChild(s);
  }
  container.appendChild(lg);
}

/**
 * Confluence-over-time chart.
 * points: [{t, raw, clean, usable, label}], fit: {curve:[{t, y}], target, tTarget} | null
 */
export function growthChart(container, points, fit) {
  container.replaceChildren();
  legend(container, [
    { kind: "dot", color: "var(--series-2)", label: "Cleaned" },
    { kind: "ring", color: "var(--series-1)", label: "Raw" },
    ...(fit ? [{ kind: "line", color: "var(--series-2)", label: "Growth curve fitted to cleaned" }] : []),
  ]);
  const W = 760;
  const H = 300;
  const m = { l: 44, r: 92, t: 12, b: 36 };
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Confluence over time, raw and cleaned" }, container);
  const tMax = Math.max(1, ...points.map((p) => p.t), ...(fit && Number.isFinite(fit.tTarget) ? [fit.tTarget] : []));
  const x = (t) => m.l + (t / tMax) * (W - m.l - m.r);
  const y = (v) => H - m.b - (v / 100) * (H - m.t - m.b);
  for (const v of [0, 25, 50, 75, 100]) {
    el("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: v === 0 ? "var(--axis)" : "var(--grid)", "stroke-width": 1 }, svg);
    text(svg, m.l - 8, y(v) + 4, `${v}%`, { "text-anchor": "end" });
  }
  for (const t of niceTicks(0, tMax, 6)) text(svg, x(t), H - m.b + 18, `${t} h`, { "text-anchor": "middle" });

  if (fit) {
    el("line", { x1: m.l, x2: W - m.r, y1: y(fit.target), y2: y(fit.target), stroke: "var(--text-2)", "stroke-width": 1 }, svg);
    text(svg, W - m.r + 6, y(fit.target) + 4, `target ${fit.target}%`);
    const d = fit.curve.filter((p) => p.t <= tMax).map((p, i) => `${i ? "L" : "M"}${x(p.t).toFixed(1)},${y(Math.min(p.y, 100)).toFixed(1)}`).join("");
    el("path", { d, fill: "none", stroke: "var(--series-2)", "stroke-width": 2, "stroke-linecap": "round", "stroke-linejoin": "round", opacity: 0.85 }, svg);
    if (Number.isFinite(fit.tTarget) && fit.tTarget <= tMax) {
      el("line", { x1: x(fit.tTarget), x2: x(fit.tTarget), y1: y(fit.target), y2: H - m.b, stroke: "var(--text-2)", "stroke-width": 1 }, svg);
      text(svg, x(fit.tTarget), H - m.b - 6, `${fit.tTarget.toFixed(0)} h`, { "text-anchor": "middle", fill: "var(--text)" });
    }
  }
  for (const p of points) {
    if (Number.isFinite(p.raw))
      el("circle", { cx: x(p.t), cy: y(p.raw), r: 4, fill: "var(--surface)", stroke: "var(--series-1)", "stroke-width": 2 }, svg);
  }
  for (const p of points) {
    if (Number.isFinite(p.clean))
      el("circle", { cx: x(p.t), cy: y(p.clean), r: 4.5, fill: p.usable ? "var(--series-2)" : "var(--surface)", stroke: p.usable ? "var(--surface)" : "var(--series-2)", "stroke-width": 2 }, svg);
  }
  const last = points[points.length - 1];
  if (last && Number.isFinite(last.clean)) text(svg, x(last.t) + 8, y(last.clean) + 4, `${last.clean.toFixed(1)}%`, { fill: "var(--text)", "font-weight": 600 });

  const cross = el("line", { y1: m.t, y2: H - m.b, stroke: "var(--axis)", "stroke-width": 1, visibility: "hidden" }, svg);
  const hit = el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" }, svg);
  hit.addEventListener("pointermove", (evt) => {
    const r = svg.getBoundingClientRect();
    const px = ((evt.clientX - r.left) / r.width) * W;
    let best = points[0];
    for (const p of points) if (Math.abs(x(p.t) - px) < Math.abs(x(best.t) - px)) best = p;
    cross.setAttribute("x1", x(best.t));
    cross.setAttribute("x2", x(best.t));
    cross.setAttribute("visibility", "visible");
    const rows = [
      { color: "var(--series-2)", value: `${best.clean.toFixed(1)}%`, label: "cleaned" },
      { color: "var(--series-1)", value: `${best.raw.toFixed(1)}%`, label: "raw" },
    ];
    showTip(evt, `${best.label} · ${best.t.toFixed(1)} h${best.usable ? "" : " · flagged"}`, rows);
  });
  hit.addEventListener("pointerleave", () => {
    cross.setAttribute("visibility", "hidden");
    hideTip();
  });
}

/**
 * Dot-and-interval chart comparing raw and cleaned per row.
 * rows: [{label, raw:[est,lo,hi], clean:[est,lo,hi]}]; unit e.g. "pp".
 */
export function intervalChart(container, rows, { unit = "", title = "", lowerIsBetter = true } = {}) {
  container.replaceChildren();
  legend(container, [
    { kind: "ring", color: "var(--series-1)", label: "Raw" },
    { kind: "dot", color: "var(--series-2)", label: "Cleaned (restore)" },
  ]);
  const rowH = 34;
  const m = { l: 230, r: 60, t: 8, b: 32 };
  const W = 760;
  const H = m.t + m.b + rows.length * rowH;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": title }, container);
  const vals = rows.flatMap((r) => [r.raw, r.clean].flatMap((v) => v.filter(Number.isFinite)));
  const hi = Math.max(...vals) * 1.08 || 1;
  const lo = Math.min(0, ...vals);
  const x = (v) => m.l + ((v - lo) / (hi - lo)) * (W - m.l - m.r);
  for (const t of niceTicks(lo, hi, 5)) {
    el("line", { x1: x(t), x2: x(t), y1: m.t, y2: H - m.b, stroke: t === 0 ? "var(--axis)" : "var(--grid)", "stroke-width": 1 }, svg);
    text(svg, x(t), H - m.b + 18, `${t}${unit ? ` ${unit}` : ""}`, { "text-anchor": "middle" });
  }
  rows.forEach((r, i) => {
    const cy = m.t + rowH * i + rowH / 2;
    text(svg, m.l - 10, cy + 4, r.label, { "text-anchor": "end", fill: "var(--text)" });
    const draw = (v, dy, color, filled) => {
      const [est, l, h] = v;
      if (Number.isFinite(l) && Number.isFinite(h))
        el("line", { x1: x(l), x2: x(h), y1: cy + dy, y2: cy + dy, stroke: color, "stroke-width": 2, "stroke-linecap": "round", opacity: 0.55 }, svg);
      el("circle", { cx: x(est), cy: cy + dy, r: filled ? 5 : 4.5, fill: filled ? color : "var(--surface)", stroke: filled ? "var(--surface)" : color, "stroke-width": 2 }, svg);
    };
    draw(r.raw, -5, "var(--series-1)", false);
    draw(r.clean, 5, "var(--series-2)", true);
    const better = lowerIsBetter ? r.clean[0] < r.raw[0] : r.clean[0] > r.raw[0];
    text(svg, W - m.r + 8, cy + 4, `${r.clean[0] >= r.raw[0] ? "+" : ""}${(r.clean[0] - r.raw[0]).toFixed(1)}`, {
      fill: better ? "var(--good)" : "var(--text-2)",
      "font-weight": 600,
    });
    const hit = el("rect", { x: 0, y: cy - rowH / 2, width: W, height: rowH, fill: "transparent" }, svg);
    const fmt = (v) => `${v[0].toFixed(2)}${Number.isFinite(v[1]) ? ` [${v[1].toFixed(2)}, ${v[2].toFixed(2)}]` : ""}${unit ? ` ${unit}` : ""}`;
    hit.addEventListener("pointermove", (evt) =>
      showTip(evt, r.label, [
        { color: "var(--series-2)", value: fmt(r.clean), label: "cleaned" },
        { color: "var(--series-1)", value: fmt(r.raw), label: "raw" },
      ]),
    );
    hit.addEventListener("pointerleave", hideTip);
  });
  text(svg, W - m.r + 8, m.t - 0 + 2, "change", { "font-size": 11 });
}
