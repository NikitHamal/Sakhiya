/* Sakhiya synthesis worker.
   Runs the whole pipeline (text normalisation, G2P, ONNX inference, iSTFT) off the main thread,
   so the page stays responsive while speech is generated.
   Started by sakhiya.js; not meant to be loaded directly. */
"use strict";
self.window = self;
let tts = null, ready = null, queue = Promise.resolve();
const cancelled = new Set();
const pendingByGroup = new Map();
const MAX_IDLE_CANCELLED = 64;
const post = (m, t) => self.postMessage(m, t || []);

function resolveNumThreads(maxThreads) {
  if (!self.crossOriginIsolated) return 1;
  const cap = (typeof maxThreads === "number" && isFinite(maxThreads) && maxThreads >= 1) ? Math.floor(maxThreads) : 4;
  const hw = (typeof navigator !== "undefined" && navigator.hardwareConcurrency) || 2;
  return Math.max(1, Math.min(cap, hw));
}

function pruneCancelled(currentGroup) {
  for (const g of cancelled) {
    if (pendingByGroup.has(g)) continue;
    if (typeof currentGroup === "number" && currentGroup > 0 && g < currentGroup) cancelled.delete(g);
  }
  if (cancelled.size > MAX_IDLE_CANCELLED) {
    for (const g of cancelled) {
      if (cancelled.size <= MAX_IDLE_CANCELLED) break;
      if (!pendingByGroup.has(g)) cancelled.delete(g);
    }
  }
}

function load(cfg) {
  const B = cfg.base, W = (cfg.workerBase || B);
  self.SAKHIYA_BASE = B;
  self.SAKHIYA_ORT = cfg.ort;
  importScripts(cfg.ort + "ort.wasm.min.js");
  self.ort.env.wasm.wasmPaths = cfg.ort;
  self.ort.env.wasm.numThreads = resolveNumThreads(cfg.maxThreads);
  for (const f of ["g2p.js", "voca_frontend.js", "prosody.js", "mixed.js", "roman.js", "modelcache.js", "tts.js"]) importScripts(W + f + (cfg.v ? "?v=" + cfg.v : ""));
}

async function init(cfg) {
  post({ type: "status", id: cfg.id, stage: "runtime" });
  load(cfg);
  await self.SK.load(cfg.base + "data/frontend.json");
  post({ type: "status", id: cfg.id, stage: "model" });
  tts = new self.SakhiyaWeb();
  await tts.init("tiny", cfg.modelUrl, { maxThreads: cfg.maxThreads });
  const single = tts.sess && tts.sess.single, names = (single && single.inputNames) || [];
  return {
    sampleRate: tts.cfg.sample_rate, loadMs: tts.loadMs || 0,
    controls: names.includes("dur_mult"), params: tts.cfg.params || 0,
    numThreads: self.ort.env.wasm.numThreads
  };
}

// Multipliers (1 = recommended) -> engine options.
function engineOptions(o) {
  const ctl = !!(tts.sess.single && tts.sess.single.inputNames && tts.sess.single.inputNames.includes("dur_mult"));
  const base = self.STYLES.neutral, n = (v, d) => (typeof v === "number" && isFinite(v) ? v : d);
  const spk = (tts.cfg.spk2id || {})[tts.cfg.default_speaker || "sakhiya"] ?? Number(tts.cfg.default_spk || 0);
  const out = {
    lang: o.lang || "ne", spk, style: "neutral",
    rate: (tts.cfg.base_rate ?? (ctl ? 1.12 : 1.0)) * n(o.speed, 1),
    pause_scale: base.pause_scale * n(o.pause, 1),
    pitch_scale: base.pitch_scale * n(o.expression, 1),
    pitch_shift: (ctl ? -0.02 : base.pitch_shift) + n(o.pitch, 0),
    energy_scale: base.energy_scale * n(o.energy, 1),
    eval_clean: !!o.eval_clean
  };
  if (typeof o.yieldStep === "boolean") out.yieldStep = o.yieldStep;
  return out;
}

self.onmessage = e => {
  const m = e.data;
  if (m.type === "init") {
    ready = init(m).then(info => post({ type: "ready", id: m.id, info }), err => { ready = null; post({ type: "error", id: m.id, message: String(err && err.message || err) }); });
  } else if (m.type === "cancel") {
    if (typeof m.group === "number" && m.group > 0) {
      cancelled.add(m.group);
      pruneCancelled(m.group);
    }
  } else if (m.type === "speak") {
    const hasGroup = typeof m.group === "number" && m.group > 0;
    if (hasGroup) {
      pendingByGroup.set(m.group, (pendingByGroup.get(m.group) || 0) + 1);
      pruneCancelled(m.group);
    }
    queue = queue.then(async () => {
      try {
        if (hasGroup && cancelled.has(m.group)) return post({ type: "cancelled", id: m.id });
        await ready;
        if (hasGroup && cancelled.has(m.group)) return post({ type: "cancelled", id: m.id });
        if (!tts) throw new Error("Model is not loaded");
        const opts = engineOptions(m.opts || {});
        if (hasGroup) opts.shouldCancel = () => cancelled.has(m.group);
        const r = await tts.say(m.text, opts);
        if (hasGroup && cancelled.has(m.group)) return post({ type: "cancelled", id: m.id });
        const wav = r.wav;
        post({ type: "audio", id: m.id, wav, sr: r.sr, ms: r.ms, norm: r.norm, phones: r.phones }, [wav.buffer]);
      } catch (err) {
        if ((err && err.cancelled) || (hasGroup && cancelled.has(m.group))) {
          post({ type: "cancelled", id: m.id });
        } else {
          post({ type: "error", id: m.id, message: String(err && err.message || err) });
        }
      } finally {
        if (hasGroup) {
          const left = (pendingByGroup.get(m.group) || 1) - 1;
          if (left <= 0) {
            pendingByGroup.delete(m.group);
            cancelled.delete(m.group);
          } else {
            pendingByGroup.set(m.group, left);
          }
        }
      }
    });
  }
};
