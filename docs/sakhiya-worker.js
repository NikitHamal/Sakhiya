/* Sakhiya synthesis worker.
   Runs the whole pipeline (text normalisation, G2P, ONNX inference, iSTFT) off the main thread,
   so the page stays responsive while speech is generated.
   Started by sakhiya.js; not meant to be loaded directly. */
"use strict";
self.window = self;
let tts = null, ready = null, queue = Promise.resolve(), loaded = false, switchGen = 0;
const cancelled = new Set();
const post = (m, t) => self.postMessage(m, t || []);

function load(cfg) {
  const B = cfg.base, W = (cfg.workerBase || B), q = cfg.v ? "?v=" + cfg.v : "";
  self.SAKHIYA_BASE = B;
  self.SAKHIYA_ORT = cfg.ort;
  importScripts(
    cfg.ort + "ort.wasm.min.js",
    ...["g2p.js", "voca_frontend.js", "prosody.js", "mixed.js", "roman.js", "modelcache.js", "tts.js"].map(f => W + f + q)
  );
  self.ort.env.wasm.wasmPaths = cfg.ort;
  self.ort.env.wasm.numThreads = 1;
}

function modelInfo() {
  const single = tts.sess && tts.sess.single, names = (single && single.inputNames) || [];
  return { sampleRate: tts.cfg.sample_rate, loadMs: tts.loadMs || 0, controls: names.includes("dur_mult"), params: tts.cfg.params || 0 };
}

async function loadFrontend(base) {
  try { return await self.SK.load(base + "data/frontend-core.json"); }
  catch (_) { return await self.SK.load(base + "data/frontend.json"); }
}

async function init(cfg) {
  if (!loaded) {
    post({ type: "status", id: cfg.id, stage: "runtime" });
    load(cfg);
    loaded = true;
  }
  post({ type: "status", id: cfg.id, stage: "model" });
  tts = new self.SakhiyaWeb();
  await Promise.all([
    loadFrontend(cfg.base),
    tts.init("tiny", cfg.modelUrl)
  ]);
  return modelInfo();
}

// Multipliers (1 = recommended) -> engine options.
function engineOptions(o) {
  const ctl = !!(tts.sess.single && tts.sess.single.inputNames && tts.sess.single.inputNames.includes("dur_mult"));
  const base = self.STYLES.neutral, n = (v, d) => (typeof v === "number" && isFinite(v) ? v : d);
  const spk = (tts.cfg.spk2id || {})[tts.cfg.default_speaker || "sakhiya"] ?? Number(tts.cfg.default_spk || 0);
  return {
    lang: o.lang || "ne", spk, style: "neutral",
    rate: (tts.cfg.base_rate ?? (ctl ? 1.12 : 1.0)) * n(o.speed, 1),
    pause_scale: base.pause_scale * n(o.pause, 1),
    pitch_scale: base.pitch_scale * n(o.expression, 1),
    pitch_shift: (ctl ? -0.02 : base.pitch_shift) + n(o.pitch, 0),
    energy_scale: base.energy_scale * n(o.energy, 1),
    eval_clean: !!o.eval_clean
  };
}

self.onmessage = e => {
  const m = e.data;
  if (m.type === "init") {
    ready = init(m).then(info => post({ type: "ready", id: m.id, info }), err => { ready = null; post({ type: "error", id: m.id, message: String(err && err.message || err) }); });
  } else if (m.type === "cancel") {
    cancelled.add(m.group);
  } else if (m.type === "switchModel") {
    const gen = ++switchGen;
    if (m.cancelGroup !== undefined) cancelled.add(m.cancelGroup);
    const p = queue.then(async () => {
      if (gen !== switchGen) { post({ type: "cancelled", id: m.id }); return null; }
      post({ type: "status", id: m.id, stage: "model" });
      if (tts && typeof tts.release === "function") await tts.release();
      else if (tts && tts.sess) {
        for (const s of Object.values(tts.sess)) { if (s && typeof s.release === "function") try { await s.release(); } catch (_) {} }
      }
      if (!tts) tts = new self.SakhiyaWeb();
      await tts.init("tiny", m.modelUrl);
      return modelInfo();
    });
    ready = p;
    queue = p.then(
      info => { if (info) post({ type: "ready", id: m.id, info }); },
      err => { post({ type: "error", id: m.id, message: String(err && err.message || err) }); }
    );
  } else if (m.type === "speak") {
    const gen = switchGen;
    queue = queue.then(async () => {
      if (cancelled.has(m.group) || gen !== switchGen) return post({ type: "cancelled", id: m.id });
      try {
        await ready;
        if (!tts || (!tts.sess.single && !tts.sess.encoder)) throw new Error("Model is not loaded");
        const r = await tts.say(m.text, engineOptions(m.opts || {}));
        const wav = r.wav;
        post({ type: "audio", id: m.id, wav, sr: r.sr, ms: r.ms, norm: r.norm, phones: r.phones }, [wav.buffer]);
      } catch (err) { post({ type: "error", id: m.id, message: String(err && err.message || err) }); }
    });
  }
};
