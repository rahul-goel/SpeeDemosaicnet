"use strict";
// "What is demosaicking?": a small crop of a Kodak image, the GRBG colour filter, the one-value-per-pixel raw,
// and a bilinear reconstruction, all computed here in the browser. Hover a pixel to see what was measured
// and what had to be guessed; click the source image to move the crop.
(() => {
  const N = 16, SCALE = 14;                 // crop size (px) and on-screen magnification
  const CFA = [[1, 0], [2, 1]];             // GRBG: channel index measured at (y % 2, x % 2)
  const NAME = ["R", "G", "B"], TINT = ["#e33", "#2b2", "#36f"];
  const q = (s) => document.querySelector(s);
  let src, crop = [0.55, 0.55], gt, raw, out, hover = null, gray = false;

  const cfa = (y, x) => CFA[y & 1][x & 1];

  function compute() {
    const c = q("#x-src-full"), W = src.width, H = src.height;
    const x0 = Math.min(W - N, Math.max(0, Math.round(crop[0] * W - N / 2))) & ~1;
    const y0 = Math.min(H - N, Math.max(0, Math.round(crop[1] * H - N / 2))) & ~1;
    const ctx = c.getContext("2d");
    c.width = W; c.height = H;
    ctx.drawImage(src, 0, 0);
    const d = ctx.getImageData(x0, y0, N, N).data;
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.5; ctx.strokeRect(x0 - 0.5, y0 - 0.5, N + 1, N + 1);
    gt = []; raw = []; out = [];
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
      const i = 4 * (y * N + x);
      gt.push([d[i], d[i + 1], d[i + 2]]);
      raw.push(d[i + cfa(y, x)]);
    }
    // Bilinear: keep the measured channel; each missing one is the weighted mean of the nearest pixels that
    // measured it (weights 2 for edge neighbours, 1 for diagonals).
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
      const p = [0, 0, 0];
      for (let ch = 0; ch < 3; ch++) {
        if (cfa(y, x) === ch) { p[ch] = raw[y * N + x]; continue; }
        let s = 0, w = 0;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          const yy = y + dy, xx = x + dx;
          if (yy < 0 || xx < 0 || yy >= N || xx >= N || cfa(yy, xx) !== ch) continue;
          const k = dy && dx ? 1 : 2;
          s += k * raw[yy * N + xx]; w += k;
        }
        p[ch] = s / w;
      }
      out.push(p);
    }
    draw();
  }

  function paint(id, fn) {
    const c = q(id), S = SCALE;
    c.width = c.height = N * S;
    const ctx = c.getContext("2d");
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) fn(ctx, y, x, S);
    ctx.strokeStyle = "rgba(255,255,255,0.25)"; ctx.lineWidth = 1;
    for (let i = 1; i < N; i++) {
      ctx.beginPath(); ctx.moveTo(i * S, 0); ctx.lineTo(i * S, N * S); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, i * S); ctx.lineTo(N * S, i * S); ctx.stroke();
    }
    if (hover) {
      const [hy, hx] = hover;
      ctx.strokeStyle = "rgba(255,255,255,0.8)"; ctx.setLineDash([3, 2]);
      ctx.strokeRect((hx - 1) * S, (hy - 1) * S, 3 * S, 3 * S);
      ctx.setLineDash([]); ctx.strokeStyle = "#ff0"; ctx.lineWidth = 2;
      ctx.strokeRect(hx * S + 1, hy * S + 1, S - 2, S - 2);
    }
  }
  const rgb = (p) => `rgb(${p.map(Math.round).join(",")})`;

  function draw() {
    paint("#x-gt", (c, y, x, S) => { c.fillStyle = rgb(gt[y * N + x]); c.fillRect(x * S, y * S, S, S); });
    paint("#x-cfa", (c, y, x, S) => {
      const ch = cfa(y, x);
      c.fillStyle = TINT[ch]; c.fillRect(x * S, y * S, S, S);
      c.fillStyle = "rgba(255,255,255,0.9)"; c.font = `bold ${S * 0.6}px sans-serif`;
      c.textAlign = "center"; c.textBaseline = "middle"; c.fillText(NAME[ch], x * S + S / 2, y * S + S / 2 + 1);
    });
    paint("#x-raw", (c, y, x, S) => {
      const v = raw[y * N + x], p = [0, 0, 0];
      if (gray) p[0] = p[1] = p[2] = v; else p[cfa(y, x)] = v;
      c.fillStyle = rgb(p); c.fillRect(x * S, y * S, S, S);
    });
    paint("#x-out", (c, y, x, S) => { c.fillStyle = rgb(out[y * N + x]); c.fillRect(x * S, y * S, S, S); });
    caption();
  }

  function caption() {
    const box = q("#x-info");
    if (!hover) { box.innerHTML = "Hover over a pixel in any of the four grids."; return; }
    const [y, x] = hover, i = y * N + x, m = cfa(y, x);
    const cell = (ch) => {
      const t = gt[i][ch], o = out[i][ch];
      return ch === m
        ? `<b style="color:${TINT[ch]}">${NAME[ch]}</b> measured <b>${t}</b>`
        : `<b style="color:${TINT[ch]}">${NAME[ch]}</b> guessed <b>${Math.round(o)}</b> <span class="text-muted">(true ${t})</span>`;
    };
    box.innerHTML = `Pixel (${x}, ${y}) sits under a <b style="color:${TINT[m]}">${NAME[m]}</b> filter: ` +
      [0, 1, 2].map(cell).join(" &middot; ") +
      `. The guesses average the neighbours in the dashed box that measured that colour.`;
  }

  function onHover(e) {
    const r = e.target.getBoundingClientRect();
    const x = Math.floor(((e.clientX - r.left) / r.width) * N), y = Math.floor(((e.clientY - r.top) / r.height) * N);
    const h = x >= 0 && y >= 0 && x < N && y < N ? [y, x] : null;
    if (String(h) !== String(hover)) { hover = h; draw(); }
  }

  async function init() {
    const info = await (await fetch("/api/info")).json();
    const names = info.suites.easy?.names || [];
    const idx = Math.max(0, names.indexOf("kodim19")); // the lighthouse fence: classic aliasing
    src = new Image();
    src.src = `/api/thumb/easy/${idx}`;
    await src.decode();
    q("#x-src-full").onclick = (e) => {
      const r = e.target.getBoundingClientRect();
      crop = [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height];
      compute();
    };
    for (const id of ["#x-gt", "#x-cfa", "#x-raw", "#x-out"]) {
      q(id).onmousemove = onHover;
      q(id).onmouseleave = () => { hover = null; draw(); };
    }
    q("#x-gray").onchange = (e) => { gray = e.target.checked; draw(); };
    compute();
  }
  init().catch((e) => { q("#x-info").textContent = `Explainer unavailable: ${e.message}`; });
})();
