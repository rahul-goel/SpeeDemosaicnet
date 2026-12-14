"use strict";
const $ = (s, r = document) => r.querySelector(s);
const el = (tag, props = {}, ...kids) => {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...kids);
  return e;
};
const fmt = (x, d = 1) => (x == null ? "–" : x.toFixed(d));
const median = (a) => { const s = [...a].sort((x, y) => x - y); return s[s.length >> 1]; };
let INFO, SUITE = "easy", INDEX = 0, ERR = null, ZOOM = [0.5, 0.5];

async function api(path, body) {
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  const j = await r.json();
  if (!r.ok) throw new Error(j.detail || r.statusText);
  return j;
}

// ---- method + compute-unit picker (pruned widths share one entry with a slider) ----
function picker(slot) {
  const pruned = INFO.methods.filter((m) => m.group === "Pruning").sort((a, b) => parseInt(a.id.slice(8)) - parseInt(b.id.slice(8)));
  const sel = el("select", { className: "form-control" });
  const groups = {};
  for (const m of INFO.methods) {
    if (m.group === "Pruning" && m !== pruned[0]) continue;
    const g = groups[m.group] || sel.appendChild(el("optgroup", { label: m.group }));
    groups[m.group] = g;
    g.append(el("option", { value: m.group === "Pruning" ? "pruned" : m.id, textContent: m.group === "Pruning" ? "Uniform channel pruning" : m.label }));
  }
  const slider = el("input", { type: "range", min: 0, max: pruned.length - 1, value: pruned.findIndex((m) => m.id === "pruned_u32") });
  const wlab = el("span", { className: "small" });
  const wrap = el("span", { className: "width-slider" }, "width ", slider, wlab);
  const unit = el("select", { className: "form-control" });
  for (const [k, v] of Object.entries(INFO.units)) unit.append(el("option", { value: k, textContent: v }));
  const id = () => (sel.value === "pruned" ? pruned[slider.value].id : sel.value);
  const sync = () => {
    wrap.style.display = sel.value === "pruned" ? "" : "none";
    wlab.textContent = ` ${pruned[slider.value].id.slice(8)}/64`;
    const m = INFO.methods.find((x) => x.id === id());
    for (const o of unit.options) o.disabled = !m.units.includes(o.value);
    if (unit.selectedOptions[0].disabled) unit.value = m.units[0];
  };
  sel.onchange = slider.oninput = sync;
  sel.value = "student";
  sync();
  slot.append(sel, wrap, unit);
  return () => ({ method: id(), unit: unit.value });
}

// ---- header + overview ----
function renderMachine() {
  const m = INFO.machine;
  $("#machine").textContent = `${m.chip} (${m.model}) · ${m.cpu} · ${m.gpu} · Neural Engine · ${m.ram_gb} GB · ${m.os} · coremltools ${m.coremltools}`;
}

function renderOverview() {
  const E = INFO.eval, U = Object.keys(INFO.units);
  const t = $("#overview");
  const h = ["Group", "Method", "Params", "MACs/px"];
  if (E) h.push("Kodak dB", "Moire dB", "DIV2K dB", ...U.map((u) => `1080p ${u.toUpperCase()} ms (fps)`));
  t.append(el("tr", {}, ...h.map((x) => el("th", { textContent: x }))));
  for (const m of INFO.methods) {
    const r = E && E.methods[m.id];
    const c = [m.group, m.label, m.params == null ? "–" : m.params.toLocaleString(), m.macs == null ? "–" : Math.round(m.macs).toLocaleString()];
    if (E) {
      c.push(...["easy", "hard", "large"].map((k) => fmt(r && r.psnr[k], 2)));
      c.push(...U.map((u) => (r && r.ms_1080p[u] != null ? `${fmt(r.ms_1080p[u])} (${fmt(1000 / r.ms_1080p[u], 0)})` : "–")));
    }
    t.append(el("tr", {}, ...c.map((x) => el("td", { textContent: x }))));
  }
  $("#overview-note").textContent = E
    ? `Measured on ${E.machine.chip}, ${E.machine.os} by demo/web/evaluate.py. PSNR: mean over Kodak24 (${E.n.easy}), the Gharbi moire test patches that do not overlap training data (${E.n.hard}) and DIV2K 2040x1356 (${E.n.large}), on the Neural Engine (fp32 model: GPU). Latency: median of 20 calls on one 1080x1920 frame.`
    : "Run demo/web/evaluate.py to fill in PSNR and latency.";
}

// ---- images ----
function renderSuites() {
  const tabs = $("#suite-tabs");
  for (const [k, s] of Object.entries(INFO.suites)) {
    const li = el("li", {}, el("a", { href: "#", textContent: s.label }));
    li.onclick = (e) => { e.preventDefault(); selectSuite(k); };
    li.dataset.k = k;
    tabs.append(li);
  }
  selectSuite("easy");
}

function selectSuite(k) {
  SUITE = k;
  for (const li of $("#suite-tabs").children) li.classList.toggle("active", li.dataset.k === k);
  $("#suite-desc").textContent = INFO.suites[k].desc;
  const box = $("#thumbs");
  box.replaceChildren(...INFO.suites[k].names.map((n, i) => {
    const img = el("img", { src: `/api/thumb/${k}/${i}`, title: n, loading: "lazy" });
    img.onclick = () => selectImage(i);
    return img;
  }));
  selectImage(0);
}

async function selectImage(i) {
  INDEX = i;
  [...$("#thumbs").children].forEach((t, j) => t.classList.toggle("sel", j === i));
  $("#p-out").removeAttribute("src");
  $("#p-out-cap").textContent = "Output";
  ERR = null;
  $("#compare").replaceChildren();
  status("#img-status", `${INFO.suites[SUITE].names[i]}`);
  const r = await api(`/api/input/${SUITE}/${i}`);
  await Promise.all([load($("#p-gt"), r.gt), load($("#p-mosaic"), r.mosaic)]);
  drawZoom();
}

const load = (img, src) => new Promise((ok) => { img.onload = ok; img.src = src; });
// Smooth when the panel shrinks the image (see app.css: .shrunk), pixelated when it enlarges it.
const fitRendering = () => {
  for (const img of document.querySelectorAll(".panels img")) img.classList.toggle("shrunk", img.naturalWidth > img.clientWidth);
};
for (const img of document.querySelectorAll(".panels img")) img.addEventListener("load", fitRendering);
window.addEventListener("resize", fitRendering);

function status(sel, text, cls = "") {
  const s = $(sel);
  s.textContent = text;
  s.className = "status " + cls;
}

async function runImage(sel) {
  const { method, unit } = sel();
  status("#img-status", "running…");
  try {
    const r = await api("/api/run", { suite: SUITE, index: INDEX, method, unit });
    await load($("#p-out"), r.out);
    ERR = await new Promise((ok) => { const i = new Image(); i.onload = () => ok(i); i.src = r.err; });
    $("#p-out-cap").textContent = r.method;
    status("#img-status", `${r.method}: PSNR ${fmt(r.psnr, 2)} dB · ${fmt(r.ms)} ms (median of ${r.ms_all.length}) on the ${r.unit} of the ${INFO.machine.chip} · ${r.placement} · ${r.shape[1]}×${r.shape[0]}`);
    drawZoom();
  } catch (e) { status("#img-status", e.message, "text-danger"); }
}

async function compareAll(sel) {
  const { unit } = sel();
  status("#img-status", `running all methods on the ${INFO.units[unit]}…`);
  try {
    const r = await api("/api/compare", { suite: SUITE, index: INDEX, unit });
    const t = $("#compare");
    t.replaceChildren(el("tr", {}, ...["Group", "Method", "Unit", "PSNR (dB)", "Latency (ms)", "FPS"].map((x) => el("th", { textContent: x }))));
    for (const x of r.rows) t.append(el("tr", {}, ...[x.group, x.label, x.unit, fmt(x.psnr, 2), fmt(x.ms), fmt(1000 / x.ms, 0)].map((v) => el("td", { textContent: v }))));
    status("#img-status", `All methods, ${r.shape[1]}×${r.shape[0]}, median of ${INFO.repeats} calls each, ${INFO.machine.chip}.`);
  } catch (e) { status("#img-status", e.message, "text-danger"); }
}

function drawZoom() {
  const src = $("#p-gt");
  if (!src.naturalWidth) return;
  const W = src.naturalWidth, H = src.naturalHeight, c = Math.min(64, W >> 1, H >> 1);
  const x = Math.round(Math.min(Math.max(ZOOM[0] * W - c / 2, 0), W - c));
  const y = Math.round(Math.min(Math.max(ZOOM[1] * H - c / 2, 0), H - c));
  for (const [id, img] of [["#z-gt", src], ["#z-mosaic", $("#p-mosaic")], ["#z-out", $("#p-out")], ["#z-err", ERR]]) {
    const cv = $(id);
    cv.width = cv.height = 256;
    const g = cv.getContext("2d");
    g.imageSmoothingEnabled = false;
    g.clearRect(0, 0, 256, 256);
    if (img && img.naturalWidth) g.drawImage(img, x, y, c, c, 0, 0, 256, 256);
  }
}

function zoomClick(e) {
  const r = e.target.getBoundingClientRect();
  ZOOM = [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height];
  drawZoom();
}

// ---- video ----
let WS = null, STREAM = null;

async function startVideo(sel) {
  const source = $("#vid-source").value;
  const cam = $("#cam"), grab = el("canvas");
  if (source === "webcam") {
    STREAM = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 } });
    cam.srcObject = STREAM;
    await cam.play();
  }
  WS = new WebSocket(`ws://${location.host}/ws/video`);
  WS.binaryType = "arraybuffer";
  const lat = [], shown = [];
  const request = async () => {
    const hdr = { source, view: $("#vid-view").value, ...sel() };
    if (source !== "webcam") return WS.send(JSON.stringify(hdr));
    grab.width = cam.videoWidth; grab.height = cam.videoHeight;
    grab.getContext("2d").drawImage(cam, 0, 0);
    const jpg = new Uint8Array(await (await new Promise((ok) => grab.toBlob(ok, "image/jpeg", 0.95))).arrayBuffer());
    const h = new TextEncoder().encode(JSON.stringify(hdr));
    const buf = new Uint8Array(4 + h.length + jpg.length);
    new DataView(buf.buffer).setUint32(0, h.length, true);
    buf.set(h, 4); buf.set(jpg, 4 + h.length);
    WS.send(buf);
  };
  WS.onopen = () => { request(); request(); }; // two in flight: see the server's /ws/video
  WS.onmessage = async (ev) => {
    const n = new DataView(ev.data).getUint32(0, true);
    const s = JSON.parse(new TextDecoder().decode(new Uint8Array(ev.data, 4, n)));
    if (s.error) { $("#v-place").textContent = s.error; return stopVideo(); }
    const bmp = await createImageBitmap(new Blob([new Uint8Array(ev.data, 4 + n)], { type: "image/jpeg" }));
    const cv = $("#vid-canvas");
    if (cv.width !== bmp.width) { cv.width = bmp.width; cv.height = bmp.height; }
    cv.getContext("2d").drawImage(bmp, 0, 0);
    lat.push(s.ms); shown.push(performance.now());
    if (lat.length > 30) { lat.shift(); shown.shift(); }
    const ms = median(lat);
    $("#v-ms").textContent = `${fmt(ms)} ms (${s.shape[1]}×${s.shape[0]})`;
    $("#v-fps").textContent = fmt(1000 / ms, 0);
    $("#v-e2e").textContent = shown.length > 1 ? fmt((1000 * (shown.length - 1)) / (shown.at(-1) - shown[0]), 0) : "–";
    $("#v-psnr").textContent = `${fmt(s.psnr, 2)} dB`;
    $("#v-place").textContent = s.placement;
    if (WS && WS.readyState === 1) request();
  };
  $("#vid-btn").textContent = "Stop";
}

function stopVideo() {
  if (WS) WS.close();
  WS = null;
  if (STREAM) STREAM.getTracks().forEach((t) => t.stop());
  STREAM = null;
  $("#vid-btn").textContent = "Start";
}

// ---- boot ----
(async () => {
  INFO = await api("/api/info");
  renderMachine();
  renderOverview();
  window.renderPareto(INFO);
  const imgSel = picker($("#img-controls .method-slot"));
  const vidSel = picker($("#vid-controls .method-slot"));
  $("#img-controls").onsubmit = (e) => { e.preventDefault(); runImage(imgSel); };
  $("#compare-btn").onclick = () => compareAll(imgSel);
  for (const id of ["#p-gt", "#p-mosaic", "#p-out"]) $(id).onclick = zoomClick;
  $("#vid-file-opt").textContent = INFO.video.label;
  $("#video-cite").textContent = `${INFO.video.label}: ${INFO.video.cite}.`;
  $("#vid-controls").onsubmit = (e) => {
    e.preventDefault();
    if (WS) stopVideo(); else startVideo(vidSel).catch((err) => { $("#v-place").textContent = err.message; stopVideo(); });
  };
  renderSuites();
})();
