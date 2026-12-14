"use strict";
// Pareto frontier: PSNR vs 1080p latency for every method, from results/demo_eval.json (INFO.eval).
// A method is on the frontier when no other method is both faster and at least as accurate.
window.renderPareto = (INFO) => {
  const E = INFO.eval, box = document.querySelector("#pareto");
  if (!E) { box.textContent = "Run demo/web/evaluate.py to plot the Pareto frontier."; return; }
  const NS = "http://www.w3.org/2000/svg";
  const GROUPS = ["Classical", "Original", "Distillation", "Quantization", "Pruning", "Combined"];
  // validated categorical palette (fixed slot order); shape is the secondary encoding
  const COLOR = { Classical: "#257de0", Original: "#f47230", Distillation: "#00b894", Quantization: "#f2a600", Pruning: "#ee7fac", Combined: "#008a17" };
  const SHAPE = { Classical: "square", Original: "diamond", Distillation: "circle", Quantization: "triangle", Pruning: "tri-down", Combined: "star" };
  const SETS = { easy: "Kodak24", hard: "Gharbi moire", large: "DIV2K" };
  const UNITS = INFO.units;
  const short = (m) => (m.group === "Pruning" ? `pruned w${m.id.slice(8)}` : m.label);

  // controls
  const sel = (opts, val) => {
    const s = Object.assign(document.createElement("select"), { className: "form-control input-sm" });
    for (const [k, v] of Object.entries(opts)) s.append(new Option(v, k));
    s.value = val;
    return s;
  };
  const dsSel = sel(SETS, "easy");
  const unitSel = sel({ best: "Fastest unit per method", ...UNITS }, "best");
  const ctl = Object.assign(document.createElement("form"), { className: "form-inline controls" });
  ctl.append("PSNR on ", dsSel, " vs 1080p latency on ", unitSel);
  const legend = Object.assign(document.createElement("div"), { className: "pareto-legend small" });
  const wrap = Object.assign(document.createElement("div"), { className: "pareto-wrap" });
  const tip = Object.assign(document.createElement("div"), { className: "pareto-tip" });
  const note = Object.assign(document.createElement("p"), { className: "small text-muted" });
  wrap.append(tip);
  box.replaceChildren(ctl, legend, wrap, note);

  const mk = (tag, attrs = {}, parent) => {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (parent) parent.append(e);
    return e;
  };
  const marker = (g, shape, x, y, r, color, filled) => {
    const a = { fill: filled ? color : "#fff", stroke: color, "stroke-width": 2 };
    if (shape === "square") return mk("rect", { x: x - r * 0.85, y: y - r * 0.85, width: r * 1.7, height: r * 1.7, rx: 1.5, ...a }, g);
    if (shape === "diamond") return mk("path", { d: `M${x},${y - r * 1.2}L${x + r * 1.2},${y}L${x},${y + r * 1.2}L${x - r * 1.2},${y}Z`, ...a }, g);
    if (shape === "triangle") return mk("path", { d: `M${x},${y - r * 1.2}L${x + r * 1.1},${y + r * 0.8}L${x - r * 1.1},${y + r * 0.8}Z`, ...a }, g);
    if (shape === "tri-down") return mk("path", { d: `M${x},${y + r * 1.2}L${x + r * 1.1},${y - r * 0.8}L${x - r * 1.1},${y - r * 0.8}Z`, ...a }, g);
    if (shape === "star") {
      const pts = [];
      for (let i = 0; i < 10; i++) {
        const rr = i % 2 ? r * 0.6 : r * 1.35, t = -Math.PI / 2 + (i * Math.PI) / 5;
        pts.push(`${x + rr * Math.cos(t)},${y + rr * Math.sin(t)}`);
      }
      return mk("path", { d: `M${pts.join("L")}Z`, ...a }, g);
    }
    return mk("circle", { cx: x, cy: y, r, ...a }, g);
  };

  // legend: group colour + shape, plus the frontier line
  for (const g of GROUPS) {
    const s = mk("svg", { width: 16, height: 16 });
    marker(s, SHAPE[g], 8, 8, 5, COLOR[g], true);
    const item = Object.assign(document.createElement("span"), { className: "pareto-key" });
    item.append(s, g);
    legend.append(item);
  }
  const fl = mk("svg", { width: 24, height: 16 });
  mk("path", { d: "M2,12H10V4H22", fill: "none", stroke: "#333", "stroke-width": 2 }, fl);
  const fitem = Object.assign(document.createElement("span"), { className: "pareto-key" });
  fitem.append(fl, "Pareto frontier (filled = on it)");
  legend.append(fitem);

  function points() {
    const ds = dsSel.value, u = unitSel.value;
    const out = [];
    for (const m of INFO.methods) {
      const r = E.methods[m.id];
      if (!r || r.psnr[ds] == null) continue;
      let unit = u, ms = r.ms_1080p[u];
      if (u === "best") [unit, ms] = Object.entries(r.ms_1080p).filter(([, v]) => v != null).sort((a, b) => a[1] - b[1])[0];
      if (ms == null) continue;
      out.push({ m, ms, unit, psnr: r.psnr[ds], psnrUnit: r.psnr_unit });
    }
    // frontier: sweep from fastest to slowest, keep each point that beats every faster one
    out.sort((a, b) => a.ms - b.ms);
    let best = -Infinity;
    for (const p of out) { p.front = p.psnr > best; if (p.front) best = p.psnr; }
    return out;
  }

  function draw() {
    const P = points();
    wrap.querySelector("svg")?.remove();
    const W = Math.max(480, wrap.clientWidth || 760), H = 440, M = { l: 52, r: 120, t: 14, b: 44 };
    const svg = mk("svg", { width: W, height: H, class: "pareto-svg" });
    wrap.prepend(svg);
    const lx0 = Math.log10(Math.min(...P.map((p) => p.ms)) / 1.3), lx1 = Math.log10(Math.max(...P.map((p) => p.ms)) * 1.3);
    const ys = P.map((p) => p.psnr), y0 = Math.floor(Math.min(...ys) - 0.5), y1 = Math.ceil(Math.max(...ys) + 0.5);
    const X = (ms) => M.l + ((Math.log10(ms) - lx0) / (lx1 - lx0)) * (W - M.l - M.r);
    const Y = (db) => H - M.b - ((db - y0) / (y1 - y0)) * (H - M.t - M.b);
    const grid = mk("g", { class: "pareto-axis" }, svg);

    // axes: log x ticks at 1-2-5, y every 1-2 dB
    for (let e = Math.floor(lx0); e <= Math.ceil(lx1); e++) for (const k of [1, 2, 5]) {
      const v = k * 10 ** e, lv = Math.log10(v);
      if (lv < lx0 || lv > lx1) continue;
      mk("line", { x1: X(v), x2: X(v), y1: M.t, y2: H - M.b, class: "grid" }, grid);
      mk("text", { x: X(v), y: H - M.b + 16, "text-anchor": "middle" }, grid).textContent = v;
    }
    const ystep = y1 - y0 > 8 ? 2 : 1;
    for (let v = y0; v <= y1; v += ystep) {
      mk("line", { x1: M.l, x2: W - M.r, y1: Y(v), y2: Y(v), class: "grid" }, grid);
      mk("text", { x: M.l - 6, y: Y(v) + 4, "text-anchor": "end" }, grid).textContent = v;
    }
    mk("text", { x: (M.l + W - M.r) / 2, y: H - 6, "text-anchor": "middle", class: "title" }, grid).textContent =
      "1080p latency, ms (log scale; lower is better) →";
    mk("text", { x: 14, y: (M.t + H - M.b) / 2, "text-anchor": "middle", class: "title",
      transform: `rotate(-90 14 ${(M.t + H - M.b) / 2})` }, grid).textContent = "PSNR, dB (higher is better)";

    // real-time budgets
    for (const [ms, lab] of [[1000 / 60, "60 fps"], [1000 / 30, "30 fps"]]) {
      if (Math.log10(ms) < lx0 || Math.log10(ms) > lx1) continue;
      mk("line", { x1: X(ms), x2: X(ms), y1: M.t, y2: H - M.b, class: "budget" }, grid);
      mk("text", { x: X(ms) + 4, y: M.t + 10, class: "budget-label" }, grid).textContent = lab;
    }

    // pruning sweep as a thin connecting line, then the frontier staircase
    const pr = P.filter((p) => p.m.group === "Pruning").sort((a, b) => a.ms - b.ms);
    if (pr.length > 1) mk("polyline", { points: pr.map((p) => `${X(p.ms)},${Y(p.psnr)}`).join(" "), fill: "none",
      stroke: COLOR.Pruning, "stroke-width": 1.5, "stroke-opacity": 0.45 }, svg);
    const F = P.filter((p) => p.front);
    let d = `M${X(F[0].ms)},${Y(F[0].psnr)}`;
    for (const p of F.slice(1)) d += `H${X(p.ms)}V${Y(p.psnr)}`;
    d += `H${W - M.r}`;
    mk("path", { d, fill: "none", stroke: "#333", "stroke-width": 2, "stroke-linejoin": "round" }, svg);
    const segs = [], soft = [];
    const chain = (pts, out) => pts.slice(1).forEach((q, i) => out.push([...pts[i], ...q]));
    chain(pr.map((p) => [X(p.ms), Y(p.psnr)]), segs);
    const fp = [[X(F[0].ms), Y(F[0].psnr)]];
    for (const p of F.slice(1)) fp.push([X(p.ms), fp.at(-1)[1]], [X(p.ms), Y(p.psnr)]);
    fp.push([W - M.r, fp.at(-1)[1]]);
    chain(fp, segs);
    for (const ms of [1000 / 60, 1000 / 30]) soft.push([X(ms), M.t, X(ms), H - M.b]);

    // markers (dominated points hollow); labels are placed afterwards by placeLabels
    const marks = mk("g", { class: "marks" }, svg), labels = [];
    for (const p of P) {
      const x = X(p.ms), y = Y(p.psnr), g = mk("g", { class: "pt" }, marks);
      mk("circle", { cx: x, cy: y, r: 12, fill: "transparent" }, g); // hit target
      mk("circle", { cx: x, cy: y, r: 7, fill: "#fff" }, g);          // surface ring
      marker(g, SHAPE[p.m.group], x, y, 5, COLOR[p.m.group], p.front);
      g.onmouseenter = () => {
        tip.innerHTML = `<b>${p.m.label}</b>${p.front ? " &middot; on the frontier" : ""}<br>` +
          `${p.psnr.toFixed(2)} dB on ${SETS[dsSel.value]} (run on ${p.psnrUnit})<br>` +
          `${p.ms.toFixed(1)} ms = ${(1000 / p.ms).toFixed(0)} fps at 1080p on ${UNITS[p.unit]}`;
        tip.style.display = "block";
        tip.style.left = `${Math.min(x + 14, W - 230)}px`;
        tip.style.top = `${y - 10}px`;
      };
      g.onmouseleave = () => { tip.style.display = "none"; };
      labels.push({ p, x: x + 9, y: y + 4 });
    }
    placeLabels(svg, labels, segs, soft, P.map((p) => [X(p.ms), Y(p.psnr)]),
      { x0: M.l + 2, y0: M.t + 14, x1: W - 4, y1: H - M.b - 2 });
  }

  // Greedy label placement: frontier labels first, each takes the candidate spot around its point with the fewest
  // collisions (labels, markers, lines, plot edge), preferring close spots; far spots get a leader line.
  function placeLabels(svg, labels, segs, soft, pts, B) {
    const hits = (r, a) => r.x < a.x + a.w && a.x < r.x + r.w && r.y < a.y + a.h && a.y < r.y + r.h;
    const segHit = (r, [x1, y1, x2, y2]) => { // Liang-Barsky clip of the segment against the box
      let t0 = 0, t1 = 1;
      const dx = x2 - x1, dy = y2 - y1;
      for (const [p, q] of [[-dx, x1 - r.x], [dx, r.x + r.w - x1], [-dy, y1 - r.y], [dy, r.y + r.h - y1]]) {
        if (p === 0) { if (q < 0) return false; continue; }
        const t = q / p;
        if (p < 0) { if (t > t1) return false; if (t > t0) t0 = t; } else { if (t < t0) return false; if (t < t1) t1 = t; }
      }
      return true;
    };
    const marks = pts.map(([x, y]) => ({ x: x - 8, y: y - 8, w: 16, h: 16 }));
    const taken = [];
    labels.sort((a, b) => b.p.front - a.p.front || a.p.ms - b.p.ms);
    for (const L of labels) {
      const t = mk("text", { class: L.p.front ? "lab front" : "lab" }, svg);
      t.textContent = short(L.p.m);
      const w = t.getComputedTextLength() + 2, h = 12, px = L.x - 9, py = L.y - 4;
      let best = null;
      for (const d of [10, 18, 28, 42, 60]) for (let k = 0; k < 16; k++) {
        const a = (k / 16) * 2 * Math.PI, cx = px + Math.cos(a) * (d + w / 2 * Math.abs(Math.cos(a))), cy = py - Math.sin(a) * (d + h / 2 * Math.abs(Math.sin(a)));
        const r = { x: cx - w / 2, y: cy - h / 2, w, h };
        let cost = d + (Math.cos(a) < -0.3 ? 4 : 0); // slight preference for the right side
        if (r.x < B.x0 || r.y < B.y0 || r.x + r.w > B.x1 || r.y + r.h > B.y1) cost += 1e5;
        for (const o of taken) if (hits(r, o)) cost += 1e4;
        for (const o of marks) if (hits(r, o)) cost += 5e3;
        for (const sg of segs) if (segHit(r, sg)) cost += 800;
        for (const sg of soft) if (segHit(r, sg)) cost += 60;
        if (!best || cost < best.cost) best = { cost, r, d };
      }
      taken.push(best.r);
      t.setAttribute("x", best.r.x + 1);
      t.setAttribute("y", best.r.y + h - 2);
      if (best.d > 20) { // leader line from the marker edge to the nearest point of the label box
        const lx = Math.max(best.r.x, Math.min(px, best.r.x + w)), ly = Math.max(best.r.y, Math.min(py, best.r.y + h));
        const len = Math.hypot(lx - px, ly - py);
        const line = mk("line", { x1: px + ((lx - px) / len) * 8, y1: py + ((ly - py) / len) * 8, x2: lx, y2: ly, class: "leader" });
        svg.insertBefore(line, svg.querySelector("g.marks")); // under the markers
      }
    }
  }

  const ds = () => {
    const u = unitSel.value;
    note.textContent = `${Object.keys(E.methods).length} methods, measured on ${E.machine.chip} by demo/web/evaluate.py. ` +
      `PSNR is the mean over ${SETS[dsSel.value]} (${E.n[dsSel.value]} images), computed on the Neural Engine in fp16 ` +
      `(Demosaicnet FP32: GPU); latency is the median of 20 Core ML calls on one 1080×1920 frame` +
      (u === "best" ? ", on whichever compute unit is fastest for that method." : ` on the ${UNITS[u]}` +
        (u === "ane" ? " (Demosaicnet FP32 has no ANE path and is left out)." : "."));
    draw();
  };
  dsSel.onchange = unitSel.onchange = ds;
  window.addEventListener("resize", draw);
  ds();
};
