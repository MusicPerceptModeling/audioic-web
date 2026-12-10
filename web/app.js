// Page logic of index.html: loads the ONNX graphs (cached in the browser),
// decodes audio files locally and computes IC and entropy with audioic.js, one
// file at a time. Files, or folders (searched recursively for audio), are
// dropped or chosen; results are offered per file, as one ZIP (CSVs in the
// folder structure of the input, plus audioic-web-log.json), and, where the
// browser allows (Chrome, Edge), written to a chosen folder as they finish.
// Audio is never uploaded: the only network requests are for the ONNX
// Runtime library and the model files.
//
// HISTORY
// 2026-11-20: written (SG) (agent)
// 2026-11-20: entropy (SG) (agent)
// 2026-11-20: folders, batch output (ZIP, output folder) and log (SG) (agent)
// 2026-11-21: models from models/ next to the page, for GitHub Pages (SG) (agent)
// 2026-11-21: plot of IC and entropy per file (plot.js) (SG) (agent)
// 2026-11-22: early length check (SG) (agent)
// 2026-11-23: entropy estimator in the log (agent)
// 2026-11-30: loudness normalisation to -23 LUFS by default, as audioic_compute.py (SG) (agent)
// 2026-12-02: at most 2 GB of GPU memory (a 4-GB GPU failed while encoding a 6-min file;
//             SG): encoder windows of 15 s (30 or 7.5 s in the settings), the context of
//             files over 5.6 min on the CPU; after a failure the file is retried with less
//             memory (SG) (agent)
// 2026-12-07: names after the model, AudioIC: audioic.js, audioic.json, cache audioic-onnx-*
//             (old adm-onnx-* caches deleted), audioic-web-log.json, audioic-web-results.zip (SG) (agent)
// 2026-12-08: one noise level, a multiple of 0.01 from 0 to 0.99 (SG) (agent)
// 2026-12-10: settings read once, when the first files are added, and locked for the
//             session, so that the log's settings hold for every file (they were read
//             per file, but logged from the first file only); Restart button (SG) (agent)
// 2026-12-10: noise level limited to 0.3-0.9 (IC biased upwards by the encoder windows below 0.3) (SG) (agent)

import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";
import * as audioic from "./audioic.js";
import { renderPlot } from "./plot.js";

const ORT_VERSION = "1.31.1";
ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
const MODEL_BASE = new URL(new URLSearchParams(location.search).get("models") || "models/", location.href);   // models/ next to the page (locally: a link to local/audioic-onnx)
const AUDIO = /\.(wav|wave|mp3|flac|m4a|aac|mp4|ogg|oga|opus|aif|aiff|aifc|caf|webm)$/i;
const $ = (id) => document.getElementById(id);
let runners = null, modelMeta = {}, backend = "", queue = Promise.resolve();
// Memory plan (see planMemory): encoder window (s) and on which device it runs,
// the longest context (frames) run on the GPU, and rows per MLP call for entropy
const plan = { encoderWindow: 15, encoderOn: "gpu", contextGpuMaxFrames: Infinity, maxRows: 16384 };
const PLAN_KEY = "audioic-web-encoder-window-cap";   // localStorage: window cap after a GPU failure on this computer
let outDir = null;                       // FileSystemDirectoryHandle (Save to folder)
const done = [];                         // { csvPath, csv } of finished files
const batch = { total: 0, finished: 0, errors: 0 };
const log = { tool: "AudioIC-Web (code/web/index.html)", files: [] };
let batchSettings = null;               // settings of this session, fixed when the first files are added
const SETTING_INPUTS = ".settings input, .settings select";

function status(text, cls = "") { $("status").textContent = text; $("status").className = cls; }

// ---- Model -------------------------------------------------------------------
// The graphs are cached in the browser under the version in audioic.json (a hash of
// the graphs, written by audioic_onnx.py export); older versions are deleted.
let cacheName = null;
async function openCache() {
  try {
    modelMeta = await (await fetch(new URL("audioic.json", MODEL_BASE), { cache: "no-store" })).json();
    cacheName = "audioic-onnx-" + modelMeta.version;
    for (const k of await caches.keys()) if (/^(audioic|adm)-onnx-/.test(k) && k !== cacheName) await caches.delete(k);
  } catch { cacheName = null; /* no audioic.json or no Cache Storage: always download */ }
}

async function loadModel(name) {
  const url = new URL(name, MODEL_BASE).href;
  let cache = null;
  try { if (cacheName) cache = await caches.open(cacheName); } catch { /* no Cache Storage (e.g., private window) */ }
  let resp = cache ? await cache.match(url) : null;
  if (!resp) {
    resp = await fetch(url);
    if (!resp.ok) throw new Error(`${name}: HTTP ${resp.status} from ${url}`);
    if (cache) await cache.put(url, resp.clone());
  }
  return new Uint8Array(await resp.arrayBuffer());
}

// ---- GPU memory ----------------------------------------------------------------
// The page aims at most GPU_BUDGET of GPU memory (SG, 2026-12-02), so that it runs
// on GPUs with 4 GB or less: peak memory as estimated in audioic.js (encoderPeakBytes:
// a 30-s window about 3.4 GB, 15 s about 1.9 GB, 7.5 s about 1.1 GB). Windows
// smaller than the chosen one are imposed after a failure (localStorage).
const GPU_BUDGET = 2e9;
let maxBinding = Infinity;   // largest buffer the GPU binds
function planMemory() {
  const cap = Number(localStorage.getItem(PLAN_KEY)) || 30, w = Math.min(Number($("encwin").value), cap);
  Object.assign(plan, { encoderWindow: w, encoderOn: "gpu" });
  if (backend !== "webgpu") { Object.assign(plan, { contextGpuMaxFrames: Infinity, maxRows: 16384 }); return; }
  if (4 * 64 * audioic.BINS * audioic.encWindowFrames(w) > maxBinding) plan.encoderOn = "cpu";
  plan.contextGpuMaxFrames = Math.floor(Math.min(Math.sqrt((GPU_BUDGET - 0.3e9) / 128), Math.sqrt(maxBinding / 32)));
  let rows = 16384;
  while (rows > 1024 && 0.1e9 + 9e4 * rows > GPU_BUDGET) rows /= 2;
  plan.maxRows = rows;
}

function planText() {
  return `encoder windows of ${plan.encoderWindow} s` + (plan.encoderOn === "cpu" ? " on the CPU (slow)" : "") +
    (backend === "webgpu" && plan.contextGpuMaxFrames < audioic.MAX_FRAMES
      ? `; context of files over ${(plan.contextGpuMaxFrames * audioic.FRAME_SEC / 60).toFixed(1)} min on the CPU` : "");
}

async function init() {
  const adapter = "gpu" in navigator ? await navigator.gpu.requestAdapter() : null;
  const providers = adapter ? ["webgpu", "wasm"] : ["wasm"];
  backend = providers[0];
  if (adapter) maxBinding = Math.min(adapter.limits.maxBufferSize, adapter.limits.maxStorageBufferBindingSize);
  planMemory();
  status(`Loading the model (about 130 MB the first time; then cached)…`);
  await openCache();
  const t0 = performance.now();
  runners = await audioic.makeRunners(ort, loadModel, providers, (graph, size) =>
    graph === "encoder" ? plan.encoderOn : size <= plan.contextGpuMaxFrames ? "gpu" : "cpu");
  if (backend === "webgpu" && ort.env.webgpu.device) {
    ort.env.webgpu.device.lost.then((info) => {
      if (info.reason === "destroyed") return;
      localStorage.setItem(PLAN_KEY, String(plan.encoderWindow === 30 ? 15 : 7.5));
      status(`The GPU stopped (${info.message || "device lost"}). Reload the page; it will use less GPU memory.`, "bad");
    });
  }
  const name = backend === "webgpu" ? "WebGPU (GPU)" : "WebAssembly (CPU; slower)";
  status(`Ready: ${name}, model loaded in ${((performance.now() - t0) / 1000).toFixed(1)} s; ${planText()}.`, "ok");
  $("encwin").addEventListener("change", () => { planMemory(); status(`Settings: ${planText()}.`, "ok"); });
  for (const el of document.querySelectorAll(SETTING_INPUTS)) el.disabled = false;   // some browsers restore a disabled state on reload
  for (const id of ["drop", "pickFiles", "pickFolder"]) $(id).disabled = false;
  $("drop").classList.remove("disabled");
}

// ---- Input -------------------------------------------------------------------
// Decode to mono float32 at 44.1 kHz (the browser resamples other rates),
// scaled to `lufs` (integrated loudness of the channels before the mono mix;
// null: as recorded). audioic_compute.py measures at the file's own rate, this page
// after the browser's resampling (same value at 44.1 kHz).
async function decode(file, lufs) {
  const ctx = new OfflineAudioContext(1, 1, audioic.SAMPLE_RATE);
  const buf = await ctx.decodeAudioData(await file.arrayBuffer());
  const channels = Array.from({ length: buf.numberOfChannels }, (_, c) => buf.getChannelData(c));
  let loudness = null, gainDb = null, gain = 1;
  if (lufs !== null) {
    loudness = audioic.integratedLoudness(channels, buf.sampleRate);
    if (!Number.isFinite(loudness)) throw new Error("the file is silent (loudness undefined)");
    gainDb = lufs - loudness;
    gain = Math.fround(10 ** (gainDb / 20));
  }
  const x = new Float32Array(buf.length);
  for (const d of channels) {
    for (let i = 0; i < d.length; i++) x[i] += Math.fround(d[i] * gain);
  }
  for (let i = 0; i < x.length; i++) x[i] /= buf.numberOfChannels;
  return { x, duration: buf.duration, loudness, gainDb };
}

// Dropped items: files and folders (recursively); entries must be taken
// synchronously in the drop event, before any await.
async function filesFromDrop(dataTransfer) {
  const entries = [...dataTransfer.items].map((i) => i.webkitGetAsEntry && i.webkitGetAsEntry()).filter(Boolean);
  const out = [];
  async function walk(entry, prefix) {
    if (entry.isFile) {
      out.push({ file: await new Promise((res, rej) => entry.file(res, rej)), path: prefix + entry.name });
    } else if (entry.isDirectory) {
      const reader = entry.createReader();
      for (let items; (items = await new Promise((res, rej) => reader.readEntries(res, rej))).length;) {
        for (const e of items) await walk(e, prefix + entry.name + "/");
      }
    }
  }
  for (const e of entries) await walk(e, "");
  return out;
}

// One noise level, a multiple of 0.01 in [0.3, 0.9] (below 0.3, IC is biased upwards by the
// encoder windows: +0.4 nats at t = 0-0.1, +0.17 at 0.3, none at 0.6; near 1 it is pure noise); rounded to two decimals so that the CSV column reads IC_0.6, not IC_0.6000000000000001.
// Kept as a list for audioic.analyse.
function parseLevels() {
  const v = Number($("levels").value), t = Math.round(v * 100) / 100;
  if ($("levels").value.trim() === "" || !Number.isFinite(v) || Math.abs(v * 100 - Math.round(v * 100)) > 1e-6 || t < 0.3 || t > 0.9)
    throw new Error("the noise level must be a multiple of 0.01 from 0.3 to 0.9");
  return [t];
}

function parseLufs() {
  if (!$("normalise").checked) return null;
  const lufs = Number($("lufs").value);
  if (!(lufs >= -70 && lufs <= 0)) throw new Error("target loudness must be between -70 and 0 LUFS");
  return lufs;
}

function settings() {
  return { levels: parseLevels(), entropy: $("entropy").checked, samples: Math.max(1, Math.round(Number($("samples").value))),
           seed: Number($("seed").value) >>> 0, lufs: parseLufs() };
}

// ---- Output ------------------------------------------------------------------
async function writeToFolder(dir, path, text) {
  const parts = path.split("/");
  for (const p of parts.slice(0, -1)) dir = await dir.getDirectoryHandle(p, { create: true });
  const w = await (await dir.getFileHandle(parts.at(-1), { create: true })).createWritable();
  await w.write(text);
  await w.close();
}

const CRC = new Uint32Array(256).map((_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1; return c >>> 0; });
function crc32(b) { let c = 0xFFFFFFFF; for (let i = 0; i < b.length; i++) c = CRC[(c ^ b[i]) & 255] ^ (c >>> 8); return (c ^ 0xFFFFFFFF) >>> 0; }

// ZIP without compression (method 0), UTF-8 names
function makeZip(files) {
  const enc = new TextEncoder(), parts = [], central = [];
  let offset = 0;
  for (const { path, text } of files) {
    const name = enc.encode(path), data = enc.encode(text), crc = crc32(data);
    const head = (sig, extra) => {
      const h = new DataView(new ArrayBuffer(extra ? 46 : 30));
      let p = 0;
      const u32 = (v) => { h.setUint32(p, v, true); p += 4; }, u16 = (v) => { h.setUint16(p, v, true); p += 2; };
      u32(sig); if (extra) u16(20); u16(20); u16(0x0800); u16(0); u16(0); u16(0x21);
      u32(crc); u32(data.length); u32(data.length); u16(name.length); u16(0);
      if (extra) { u16(0); u16(0); u16(0); u32(0); u32(offset); }
      return new Uint8Array(h.buffer);
    };
    const local = head(0x04034b50, false);
    parts.push(local, name, data);
    central.push(head(0x02014b50, true), name);
    offset += local.length + name.length + data.length;
  }
  const cdSize = central.reduce((s, b) => s + b.length, 0), end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true); end.setUint16(8, files.length, true); end.setUint16(10, files.length, true);
  end.setUint32(12, cdSize, true); end.setUint32(16, offset, true);
  return new Blob([...parts, ...central, new Uint8Array(end.buffer)], { type: "application/zip" });
}

function logText() { return JSON.stringify(log, null, 2) + "\n"; }

function updateBatch() {
  const { total, finished, errors } = batch;
  $("batch").textContent = total ? `${finished} of ${total} files done${errors ? `, ${errors} with errors` : ""}` +
    (outDir ? ` · saving to “${outDir.name}”` : "") : "";
  $("zipBtn").disabled = done.length === 0;
}

// ---- Analysis ----------------------------------------------------------------
function addRow(path) {
  const tr = document.createElement("tr");
  tr.innerHTML = `<td></td><td class="info">Waiting…</td><td><progress max="1" value="0"></progress></td><td class="out"></td>`;
  tr.cells[0].textContent = path;
  $("results").append(tr);
  return { info: tr.querySelector(".info"), bar: tr.querySelector("progress"), out: tr.querySelector(".out") };
}

async function analyseFile({ file, path }, row) {
  const t0 = performance.now(), csvPath = path.replace(/\.[^./]+$/, "") + ".csv";
  const record = { path, csv: csvPath };
  try {
    const opts = batchSettings;
    if (!log.settings) {
      log.started = new Date().toISOString();
      log.settings = { lufs: opts.lufs, loudness_standard: opts.lufs === null ? null : "ITU-R BS.1770-4", noise_levels: opts.levels, entropy: opts.entropy, mc_samples: opts.samples, entropy_estimator: "expected log N(z0)", seed: opts.seed,
                       euler_steps: audioic.STEPS, ic_runs: audioic.RUNS, entropy_runs: 1,
                       encoder_chunk_sec: +(audioic.PA_CHUNK * audioic.HOP / audioic.SAMPLE_RATE).toFixed(3) };
      log.gpu_budget_gb = GPU_BUDGET / 1e9;
      log.gpu_max_binding_gb = maxBinding === Infinity ? null : +(maxBinding / 1e9).toFixed(2);
      log.model_version = modelMeta.version || null;
      log.onnxruntime_web = ORT_VERSION;
      log.backend = backend;
      log.user_agent = navigator.userAgent;
    }
    row.info.textContent = "Decoding…";
    const { x, duration, loudness, gainDb } = await decode(file, opts.lufs);
    if (loudness !== null) Object.assign(record, { loudness_lufs: +loudness.toFixed(3), gain_db: +gainDb.toFixed(3) });
    if (duration > audioic.MAX_SEC + 60) throw new Error(audioic.tooLong(Math.round(duration / audioic.FRAME_SEC)));   // clearly too long, even after trimming silence
    // On a failure in the GPU (out of memory), retry with less memory: a
    // smaller encoder window, then the encoder on the CPU; the context on the
    // CPU and smaller entropy batches. The plan is kept for the next files.
    let res = null, stage = "";
    for (;;) {
      try {
        res = await audioic.analyse(runners, x, opts.levels, { ...opts, encoderWindow: plan.encoderWindow, maxRows: plan.maxRows }, (what, p) => {
          stage = what; row.info.textContent = `${duration.toFixed(1)} s · ${what}…`; row.bar.value = p;
        });
        break;
      } catch (e) {
        const msg = String(e.message || e);
        if (backend !== "webgpu" || /too long|too short|silent|noise levels/.test(msg)) throw e;
        const before = planText();
        if (stage === "Encoding") {
          if (plan.encoderOn === "cpu") throw e;
          if (plan.encoderWindow > 7.5) plan.encoderWindow = plan.encoderWindow === 30 ? 15 : 7.5;
          else Object.assign(plan, { encoderWindow: 15, encoderOn: "cpu" });
          localStorage.setItem(PLAN_KEY, String(plan.encoderWindow));
        } else if (plan.contextGpuMaxFrames > 0 || plan.maxRows > 1024) {
          plan.contextGpuMaxFrames = 0;
          plan.maxRows = Math.max(1024, plan.maxRows / 4);
        } else throw e;
        (record.retries ||= []).push({ stage, error: msg, before, after: planText() });
        row.info.textContent = `${duration.toFixed(1)} s · GPU failed (${stage}); retrying with less memory…`;
      }
    }
    const sec = (performance.now() - t0) / 1000;
    row.bar.value = 1;
    row.info.textContent = `${duration.toFixed(1)} s · ${res.frames} frames · encoding ${res.timing.encode_sec.toFixed(1)} s · total ${sec.toFixed(1)} s`;
    Object.assign(record, { encoder_window_sec: plan.encoderWindow, encoder_on: plan.encoderOn,
                            context_on: backend === "webgpu" && res.frames <= plan.contextGpuMaxFrames ? "gpu" : "cpu",
                            entropy_rows_per_call: plan.maxRows });
    Object.assign(record, { duration_sec: +duration.toFixed(3), frames: res.frames, nan_head: res.head, nan_tail: res.tail,
                            seconds: +sec.toFixed(1), timing: res.timing, settings: opts });
    done.push({ csvPath, csv: res.csv });
    const plotData = { title: path, frameSec: audioic.FRAME_SEC, head: res.head, tail: res.tail, levels: opts.levels,
                       ics: res.ics, ents: res.ents };
    const btn = document.createElement("button");
    btn.textContent = "Plot";
    btn.className = "small";
    btn.addEventListener("click", () => { renderPlot($("plot"), plotData); $("plot").scrollIntoView({ behavior: "smooth", block: "nearest" }); });
    row.out.append(btn, " ");
    if (!$("plot").hasChildNodes()) renderPlot($("plot"), plotData);   // the first result is shown at once
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([res.csv], { type: "text/csv" }));
    a.download = csvPath.split("/").at(-1);
    a.textContent = "CSV";
    row.out.append(a);
    if (outDir) await writeToFolder(outDir, csvPath, res.csv);
  } catch (e) {
    record.error = String(e.message || e);
    row.info.textContent = "Error: " + record.error;
    row.info.classList.add("bad");
    batch.errors++;
  }
  log.files.push(record);
  if (outDir) await writeToFolder(outDir, "audioic-web-log.json", logText()).catch(() => {});
  batch.finished++;
  updateBatch();
}

// The settings are read once, when the first files are added, and then locked,
// so that every file of the session (and the log) has the same settings; Restart
// reloads the page to change them.
function lockSettings() {
  try { batchSettings = settings(); } catch (e) { status("Settings: " + e.message + ".", "bad"); return false; }
  for (const el of document.querySelectorAll(SETTING_INPUTS)) el.disabled = true;
  $("restartBtn").hidden = false;
  $("locked").hidden = false;
  return true;
}

function addFiles(items) {
  if (!runners) return;
  const audio = items.filter(({ path }) => AUDIO.test(path)).sort((a, b) => a.path.localeCompare(b.path));
  const skipped = items.length - audio.length;
  if (skipped) status(`Skipped ${skipped} file(s) that are not audio (by extension).`);
  if (!audio.length || (!batchSettings && !lockSettings())) return;   // lock only when there is something to analyse
  batch.total += audio.length;
  updateBatch();
  for (const item of audio) {
    const row = addRow(item.path);
    queue = queue.then(() => analyseFile(item, row));   // one file at a time
  }
}

// ---- Wiring ------------------------------------------------------------------
const drop = $("drop");
const fromInput = (files) => [...files].map((f) => ({ file: f, path: f.webkitRelativePath || f.name }));
$("pickFiles").addEventListener("click", () => $("fileInput").click());
$("pickFolder").addEventListener("click", () => $("folderInput").click());
for (const id of ["fileInput", "folderInput"]) {
  $(id).addEventListener("change", (e) => { addFiles(fromInput(e.target.files)); e.target.value = ""; });
}
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", async (e) => {
  e.preventDefault(); drop.classList.remove("over");
  if (runners) addFiles(await filesFromDrop(e.dataTransfer));
});
$("restartBtn").addEventListener("click", () => {
  const unsaved = done.length && !outDir, running = batch.finished < batch.total;
  if ((unsaved || running) && !confirm((running ? "Files are still being analysed. " : "") +
      "Restart with new settings? The results on this page will be cleared" + (unsaved ? "; download them first (ZIP)." : ".")))
    return;
  location.reload();
});
$("zipBtn").addEventListener("click", () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(makeZip([...done.map((d) => ({ path: d.csvPath, text: d.csv })),
                                        { path: "audioic-web-log.json", text: logText() }]));
  a.download = "audioic-web-results.zip";
  a.click();
});
if ("showDirectoryPicker" in window) {
  $("folderBtn").hidden = false;
  $("folderBtn").addEventListener("click", async () => {
    try {
      outDir = await window.showDirectoryPicker({ mode: "readwrite" });
      for (const d of done) await writeToFolder(outDir, d.csvPath, d.csv);   // results so far
      if (log.files.length) await writeToFolder(outDir, "audioic-web-log.json", logText());
      updateBatch();
    } catch (e) { if (e.name !== "AbortError") status("Could not use that folder: " + e.message, "bad"); }
  });
}
init().catch((e) => status("Could not load the model: " + (e.message || e), "bad"));
