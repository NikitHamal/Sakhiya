/* Sakhiya synthesis worker.
   Runs the whole pipeline (text normalisation, G2P, GGUF or ONNX inference, mastering) off the main thread,
   so the page stays responsive while speech is generated.
   Started by sakhiya.js; not meant to be loaded directly. */
"use strict";
self.window = self;
const WORKER_SCRIPTS = ["gguf_session.js", "laya_sf.js", "g2p.js", "voca_frontend.js", "prosody.js", "mixed.js", "roman.js", "modelcache.js", "tts.js"];
let tts = null, ready = null, queue = Promise.resolve();
let workerPronunciations = [];
let cancelledThrough = 0;
let cancelView = null;
let scriptsLoaded = false, frontendReady = null, normalizeWrapped = false, ggufPreloaded = false, layaGgufPreloaded = false;
const DEFAULT_MODEL_CACHE_CAPACITY = 4;
const modelCache = new Map();
const modelUrlAliases = new Map();
const post = (m, t) => self.postMessage(m, t || []);

function isCancelled(group) {
  if (!(group > 0)) return false;
  if (group <= cancelledThrough) return true;
  if (cancelView) {
    const atomicGroup = Atomics.load(cancelView, 0);
    if (atomicGroup > cancelledThrough) cancelledThrough = atomicGroup;
    if (group <= cancelledThrough) return true;
  }
  return false;
}

function yieldToMacrotask() {
  if (typeof MessageChannel === "function") {
    return new Promise(resolve => {
      const ch = new MessageChannel();
      ch.port1.onmessage = () => {
        ch.port1.onmessage = null;
        resolve();
      };
      ch.port2.postMessage(null);
    });
  }
  return new Promise(resolve => setTimeout(resolve, 0));
}

function modelCacheCapacity() {
  const cap = Number(self.SAKHIYA_MODEL_CACHE_CAPACITY);
  return Number.isFinite(cap) && cap >= 1 ? Math.floor(cap) : DEFAULT_MODEL_CACHE_CAPACITY;
}

function workerModelFolder(id) {
  switch (String(id || "").trim().toLowerCase()) {
    case "sakhiya-2-lite": return "micro-am2";
    case "sakhiya-2-nano": return "nano";
    case "sakhiya-2-femto": return "femto";
    case "v2b": return "sakhiya-2";
    case "sakhiya-studio-mini": return "sakhiya-laya";
    default: return String(id || "").trim();
  }
}

function isMemoryError(err) {
  if (!err) return false;
  if (err instanceof RangeError) return true;
  const msg = String(err.message || err);
  return /\b(?:out of memory|oom|memory access out of bounds|cannot allocate|allocation failed|failed to allocate|insufficient memory|wasm.*memory|buffer.*alloc)\b/i.test(msg);
}

async function disposeEngine(engine) {
  if (!engine) return;
  if (typeof engine.disposeSessions === "function") {
    try { await engine.disposeSessions(); } catch (_) {}
  } else if (engine.sess) {
    await releaseSessions(engine.sess);
    engine.sess = {};
  }
}

function removeAliasesFor(resolvedUrl) {
  for (const [alias, target] of modelUrlAliases.entries()) {
    if (target === resolvedUrl) modelUrlAliases.delete(alias);
  }
}

function getCachedModel(modelUrl, fallbackModelUrl) {
  let key = null;
  if (modelUrl && modelCache.has(modelUrl)) key = modelUrl;
  else if (modelUrl && modelUrlAliases.has(modelUrl)) {
    const mapped = modelUrlAliases.get(modelUrl);
    if (modelCache.has(mapped)) key = mapped;
    else modelUrlAliases.delete(modelUrl);
  }
  if (!key && fallbackModelUrl && modelCache.has(fallbackModelUrl)) key = fallbackModelUrl;
  if (!key) return null;
  const entry = modelCache.get(key);
  // Touch LRU order (delete + re-insert moves key to most-recently-used end).
  modelCache.delete(key);
  modelCache.set(key, entry);
  return entry;
}

async function evictLruModel(keepUrl) {
  for (const key of modelCache.keys()) {
    if (keepUrl && key === keepUrl) continue;
    const evicted = modelCache.get(key);
    modelCache.delete(key);
    removeAliasesFor(key);
    if (evicted && evicted.engine) {
      if (tts === evicted.engine) tts = null;
      await disposeEngine(evicted.engine);
    }
    return true;
  }
  return false;
}

async function putCachedModel(resolvedUrl, entry, requestedUrl) {
  if (modelCache.has(resolvedUrl)) {
    modelCache.delete(resolvedUrl);
  } else {
    const cap = modelCacheCapacity();
    while (modelCache.size >= cap) {
      const evicted = await evictLruModel(resolvedUrl);
      if (!evicted) break;
    }
  }
  modelCache.set(resolvedUrl, entry);
  if (requestedUrl && requestedUrl !== resolvedUrl) {
    modelUrlAliases.set(requestedUrl, resolvedUrl);
  }
}

async function evictModelByEngine(engine) {
  if (!engine) return;
  for (const [key, entry] of modelCache.entries()) {
    if (entry && entry.engine === engine) {
      modelCache.delete(key);
      removeAliasesFor(key);
      break;
    }
  }
  await disposeEngine(engine);
}

function sanitizeWorkerPronunciations(rules) {
  if (self.SakhiyaPronunciations && typeof self.SakhiyaPronunciations.sanitize === "function") {
    return self.SakhiyaPronunciations.sanitize(rules);
  }
  if (!Array.isArray(rules)) return [];
  const validLangs = new Set(["all", "ne", "en", "ne-en"]);
  const out = [];
  for (let i = 0; i < rules.length; i++) {
    const r = rules[i];
    if (!r || typeof r !== "object" || typeof r.from !== "string" || typeof r.to !== "string") continue;
    const from = r.from.normalize("NFC"), to = r.to.normalize("NFC");
    if (!from.trim() || !to.trim()) continue;
    const lang = typeof r.lang === "string" && validLangs.has(r.lang.trim().toLowerCase()) ? r.lang.trim().toLowerCase() : "all";
    out.push({ from, to, caseSensitive: !!r.caseSensitive, wholeWord: r.wholeWord !== false, lang, enabled: r.enabled !== false });
  }
  return out;
}

function mergeWorkerPronunciations(baseRules, overrideRules) {
  if (self.SakhiyaPronunciations && typeof self.SakhiyaPronunciations.merge === "function") {
    return self.SakhiyaPronunciations.merge(baseRules, overrideRules);
  }
  const base = sanitizeWorkerPronunciations(baseRules);
  const overrides = sanitizeWorkerPronunciations(overrideRules);
  if (!overrides.length) return base;
  if (!base.length) return overrides;
  const keyOf = r => `${r.caseSensitive ? r.from : r.from.toLowerCase()}\u0000${r.lang}`;
  const overrideKeys = new Set(overrides.map(keyOf));
  return base.filter(r => !overrideKeys.has(keyOf(r))).concat(overrides);
}

function load(cfg) {
  const B = cfg.base, W = (cfg.workerBase || B);
  self.SAKHIYA_BASE = B;
  self.SAKHIYA_ORT = cfg.ort;
  if (cfg.v) self.SAKHIYA_VERSION = String(cfg.v);
  if (!scriptsLoaded) {
    const q = cfg.v ? "?v=" + cfg.v : "";
    importScripts(...WORKER_SCRIPTS.map(f => W + f + q));
    scriptsLoaded = true;
  }
}

function installNormalizeWrapper() {
  if (normalizeWrapped) return;
  normalizeWrapped = true;
  if (self.SK.onRomanState) {
    self.SK.onRomanState(state => {
      post({ type: "roman", state });
    });
  }
  if (self.SK.onRomanProgress) {
    let lastRomanPost = 0;
    self.SK.onRomanProgress(p => {
      const now = performance.now();
      const done = p.cached || (p.total > 0 && p.loaded >= p.total);
      if (!done && p.loaded > 0 && now - lastRomanPost < 80) return;
      lastRomanPost = now;
      post({ type: "roman", state: "loading", loaded: p.loaded || 0, total: p.total || 0, cached: !!p.cached, file: p.file || "" });
    });
  }
  // GGUF does not initialize ONNX Runtime. roman.js still needs it for its
  // transliterator. Only load it for Latin words left after unit expansion.
  const normalize = self.SK.normalizeAsync;
  self.SK.normalizeAsync = async (text, lang = 'ne') => {
    if (!self.ort && lang !== 'sa' && lang !== 'en' && /[A-Za-z]/.test(self.SK.expand(text))) {
      post({ type: "roman", state: "loading", loaded: 0, total: 0, cached: false });
      try { await tts._ensureOrt(); }
      catch (err) { console.warn('Roman runtime unavailable, using lexicon', err); }
    }
    return normalize(text, lang);
  };
}

async function releaseSessions(sess) {
  if (!sess) return;
  const disposed = new Set();
  for (const s of Object.values(sess)) {
    if (!s || disposed.has(s)) continue;
    disposed.add(s);
    try {
      if (s._isGGUF && typeof s.dispose === "function") await s.dispose();
      else if (typeof s.release === "function") await s.release();
      else if (typeof s.dispose === "function") await s.dispose();
    } catch (_) {}
  }
}

async function loadModelFromUrl(cfg, modelUrl, requestedUrl) {
  const attemptLoad = async () => {
    const engine = new self.SakhiyaWeb();
    // Seed the engine with the same config used to version its cache keys.
    const config = await fetch(modelUrl + 'config.json', { cache: 'no-cache' });
    if (!config.ok) throw new Error('Model config HTTP ' + config.status);
    const parsed = await config.json();
    engine.base = modelUrl;
    engine.cfg = parsed;
    engine.variant = null;
    engine.sess = {};
    engine._vocoderUrl = null;
    self.MC.registerModel(engine.base, engine.cfg.model_rev);
    let wasmP = Promise.resolve();
    if (!ggufPreloaded && parsed && parsed.single_graph && !parsed.studio_flow && !parsed.laya_sf && self.SakhiyaGGUF && typeof self.SakhiyaGGUF.preload === "function") {
      ggufPreloaded = true;
      const wasmBase = (cfg.base || self.SAKHIYA_BASE || "") + "wasm/";
      wasmP = self.SakhiyaGGUF.preload(wasmBase).catch(() => { ggufPreloaded = false; return null; });
    } else if (!layaGgufPreloaded && parsed && parsed.laya_sf && parsed.gguf_file && self.SakhiyaGGUF && typeof self.SakhiyaGGUF.preloadLaya === "function") {
      layaGgufPreloaded = true;
      const wasmBase = (cfg.base || self.SAKHIYA_BASE || "") + "wasm/";
      wasmP = self.SakhiyaGGUF.preloadLaya(wasmBase).catch(() => { layaGgufPreloaded = false; return null; });
    }
    let lastModelPost = 0;
    try {
      const expectedBytes = Number(cfg.expectedBytes) || 0;
      await Promise.all([
        wasmP,
        engine.init('tiny', modelUrl, p => {
          const now = performance.now();
          const done = p.phase === "initializing" || p.cached || (p.total > 0 && p.loaded >= p.total);
          if (!done && p.loaded > 0 && now - lastModelPost < 80) return;
          lastModelPost = now;
          const msg = {
            type: "status", id: cfg.id, stage: "model",
            loaded: p.loaded || 0, total: p.total || 0, cached: !!p.cached
          };
          if (p.phase) msg.phase = p.phase;
          if (typeof p.part === "number") msg.part = p.part;
          if (typeof p.parts === "number") msg.parts = p.parts;
          post(msg);
        }, expectedBytes),
      ]);
    } catch (err) {
      await disposeEngine(engine);
      throw err;
    }
    const single = engine.sess && engine.sess.single, names = (single && single.inputNames) || [];
    const info = { sampleRate: engine.cfg.sample_rate, loadMs: engine.loadMs || 0, controls: names.includes("dur_mult") || !!(engine.laya || (engine.cfg && engine.cfg.laya_sf)), params: engine.cfg.params || 0 };
    await putCachedModel(modelUrl, { engine, info, url: modelUrl }, requestedUrl || modelUrl);
    tts = engine;
    return info;
  };

  for (;;) {
    try {
      return await attemptLoad();
    } catch (err) {
      if (isMemoryError(err) && modelCache.size > 0) {
        const evicted = await evictLruModel(null);
        if (evicted) continue;
      }
      throw err;
    }
  }
}

async function loadModel(cfg) {
  const expectedBytes = Number(cfg.expectedBytes) || 0;
  post({ type: "status", id: cfg.id, stage: "model", loaded: 0, total: expectedBytes, cached: false, phase: "downloading" });
  try {
    return await loadModelFromUrl(cfg, cfg.modelUrl, cfg.modelUrl);
  } catch (err) {
    if (!cfg.fallbackModelUrl || cfg.fallbackModelUrl === cfg.modelUrl) throw err;
    console.warn(`Primary model load failed (${cfg.modelUrl}); falling back to ${cfg.fallbackModelUrl}:`, err && err.message ? err.message : err);
    return await loadModelFromUrl(cfg, cfg.fallbackModelUrl, cfg.modelUrl);
  }
}

function resolveSpeakModelUrls(m) {
  if (m.modelUrl) {
    return { modelUrl: m.modelUrl, fallbackModelUrl: m.fallbackModelUrl || null };
  }
  if (m.model) {
    const base = (self.SAKHIYA_BASE || "").replace(/\/?$/, "/");
    return { modelUrl: base + "models/" + workerModelFolder(m.model) + "/", fallbackModelUrl: null };
  }
  return null;
}

async function ensureSpeakModel(m) {
  const resolved = resolveSpeakModelUrls(m);
  if (!resolved) return tts;
  const cached = getCachedModel(resolved.modelUrl, resolved.fallbackModelUrl);
  if (cached && cached.engine) {
    tts = cached.engine;
    return tts;
  }
  await loadModel({
    id: m.id,
    base: self.SAKHIYA_BASE,
    modelUrl: resolved.modelUrl,
    fallbackModelUrl: resolved.fallbackModelUrl,
    expectedBytes: m.expectedBytes
  });
  return tts;
}

async function init(cfg) {
  post({ type: "status", id: cfg.id, stage: "runtime" });
  if (cfg.cancelSab && typeof Int32Array === "function" && typeof Atomics === "object") {
    try {
      if (cfg.cancelSab.byteLength >= 4) {
        cancelView = new Int32Array(cfg.cancelSab);
      }
    } catch (_) {
      cancelView = null;
    }
  }
  load(cfg);
  if (Array.isArray(cfg.pronunciations)) {
    workerPronunciations = sanitizeWorkerPronunciations(cfg.pronunciations);
  }
  if (!frontendReady) {
    frontendReady = self.SK.load(cfg.base + "data/frontend.json").catch(err => {
      frontendReady = null;
      throw err;
    });
  }
  const [, info] = await Promise.all([frontendReady, loadModel(cfg)]);
  installNormalizeWrapper();
  return info;
}

// Multipliers (1 = recommended) -> engine options.
function engineOptions(o) {
  const ctl = !!(tts.sess.single && tts.sess.single.inputNames && tts.sess.single.inputNames.includes("dur_mult"));
  const base = self.STYLES.neutral, n = (v, d) => (typeof v === "number" && isFinite(v) ? v : d);
  const spk = (tts.cfg.spk2id || {})[tts.cfg.default_speaker || "sakhiya"] ?? Number(tts.cfg.default_spk || 0);
  const opts = {
    lang: (tts.cfg && tts.cfg.lang) || o.lang || "ne", spk, style: "neutral",
    rate: (tts.cfg.base_rate ?? tts.cfg.default_speed ?? 1.0) * n(o.speed, 1),
    pause_scale: base.pause_scale * n(o.pause, 1),
    pitch_scale: base.pitch_scale * n(o.expression, 1),
    expression: n(o.expression, tts.cfg.default_pitch_range ?? 1),
    pitch_shift: (ctl ? -0.02 : base.pitch_shift) + n(o.pitch, 0),
    energy_scale: base.energy_scale,
    eval_clean: !!o.eval_clean
  };
  const effectivePronunciations = mergeWorkerPronunciations(workerPronunciations, o.pronunciations);
  if (effectivePronunciations.length) {
    opts.pronunciations = effectivePronunciations;
  }
  return opts;
}

// Collect sentence metadata because the shared long-form master returns raw text
// and placeholder timings. The worker serializes all renders for this engine.
async function render(text, opts, streamCtx) {
  const start = performance.now(), sentences = [];
  const engine = Object.create(tts);
  engine.say = async (sentence, options) => {
    const result = await tts.say(sentence, options);
    sentences.push({ norm: result.norm, phones: result.phones });
    return result;
  };
  const isLaya = !!(tts && (tts.laya || (tts.cfg && tts.cfg.laya_sf)));
  const clearCfg = isLaya ? !!(tts.cfg && tts.cfg.clear_speech === true) : !(tts.cfg && tts.cfg.clear_speech === false);
  const wantClear = !opts.eval_clean && clearCfg && !(self.SK.isLetter && self.SK.isLetter(text));
  const eOpts = engineOptions(opts);
  if (wantClear) eOpts.clear_speech = true;
  if (opts.streamLaya !== undefined) eOpts.streamLaya = !!opts.streamLaya;
  const group = streamCtx ? streamCtx.group : 0;
  if (group > 0) eOpts.shouldCancel = () => isCancelled(group);
  const canStream = !!(
    streamCtx && streamCtx.streamSlices && isLaya && !opts.eval_clean && opts.streamLaya !== false &&
    tts && tts.sess && tts.sess.laya_gguf &&
    typeof tts.sess.laya_gguf.startStream === "function" &&
    typeof tts.sess.laya_gguf.readPcm16 === "function"
  );
  if (canStream) {
    const hasEnergy = !opts.eval_clean && Number.isFinite(opts.energy) && opts.energy !== 1;
    const energyGain = hasEnergy ? Math.max(0, Math.min(1.5, opts.energy)) : 1;
    eOpts.onPcm16Slice = async (pcm16, meta) => {
      if (isCancelled(group)) {
        if (tts && tts.sess && tts.sess.laya_gguf && typeof tts.sess.laya_gguf.cancel === "function") {
          try { tts.sess.laya_gguf.cancel(); } catch (_) {}
        }
        return;
      }
      if (pcm16 && pcm16.length > 0) {
        let outPcm = pcm16;
        if (hasEnergy) {
          outPcm = new Int16Array(pcm16.length);
          for (let i = 0; i < pcm16.length; i++) {
            const x = (pcm16[i] / 32767) * energyGain;
            const y = Math.abs(x) <= 0.9 ? x : Math.sign(x) * (0.9 + 0.1 * Math.tanh((Math.abs(x) - 0.9) * 10));
            outPcm[i] = Math.max(-32768, Math.min(32767, Math.round(y * 32767)));
          }
        } else if (outPcm.byteOffset !== 0 || outPcm.byteLength !== outPcm.buffer.byteLength) {
          outPcm = outPcm.slice();
        }
        post({ type: "slice", id: streamCtx.id, pcm16: outPcm, sr: (meta && meta.sr) || (tts.cfg && tts.cfg.sample_rate) || 24000 }, [outPcm.buffer]);
      }
      if (!cancelView) {
        await yieldToMacrotask();
      }
    };
  }
  const r = await tts.say.call(engine, text, eOpts);
  if (r.cancelled || isCancelled(group)) {
    r.cancelled = true;
    r.ms = performance.now() - start;
    return r;
  }
  if (sentences.length) {
    r.norm = sentences.map(s => s.norm).join(' ');
    r.phones = sentences.map(s => s.phones).join(' | ');
  }
  if (wantClear && !r.clear_speech_applied) tts.clearSpeech(r.wav, r.sr);
  // Apply output gain after peak normalization, with a soft knee above 90%.
  if (!r.streamed && !opts.eval_clean && Number.isFinite(opts.energy) && opts.energy !== 1) {
    const gain = Math.max(0, Math.min(1.5, opts.energy));
    for (let i = 0; i < r.wav.length; i++) {
      const x = r.wav[i] * gain;
      r.wav[i] = Math.abs(x) <= 0.9 ? x : Math.sign(x) * (0.9 + 0.1 * Math.tanh((Math.abs(x) - 0.9) * 10));
    }
  }
  r.ms = performance.now() - start;
  return r;
}

self.onmessage = e => {
  const m = e.data;
  if (m.type === "init") {
    ready = init(m).then(
      info => post({ type: "ready", id: m.id, info }),
      err => { tts = null; ready = null; post({ type: "error", id: m.id, message: String(err && err.message || err) }); }
    );
  } else if (m.type === "switchModel") {
    queue = queue.then(async () => {
      if (ready) { try { await ready; } catch (_) {} }
      if (tts) {
        await evictModelByEngine(tts);
      }
      tts = null;
      ready = null;
      try {
        if (frontendReady) await frontendReady;
        const info = await loadModel(m);
        installNormalizeWrapper();
        ready = Promise.resolve();
        post({ type: "ready", id: m.id, info });
      } catch (err) {
        tts = null;
        ready = null;
        post({ type: "error", id: m.id, message: String(err && err.message || err) });
      }
    });
  } else if (m.type === "setPronunciations") {
    queue = queue.then(() => {
      workerPronunciations = sanitizeWorkerPronunciations(m.pronunciations);
    });
  } else if (m.type === "cancel") {
    cancelledThrough = Math.max(cancelledThrough, m.group);
    if (tts && tts.sess && tts.sess.laya_gguf && typeof tts.sess.laya_gguf.cancel === "function") {
      try { tts.sess.laya_gguf.cancel(); } catch (_) {}
    }
  } else if (m.type === "speak") {
    queue = queue.then(async () => {
      if (isCancelled(m.group)) return post({ type: "cancelled", id: m.id });
      try {
        await ready;
        if (isCancelled(m.group)) return post({ type: "cancelled", id: m.id });
        if (m.modelUrl || m.model) {
          await ensureSpeakModel(m);
          if (isCancelled(m.group)) return post({ type: "cancelled", id: m.id });
        }
        if (!tts) throw new Error("Model is not loaded");
        const streamCtx = { id: m.id, group: m.group, streamSlices: !!m.streamSlices };
        let r;
        try {
          r = await render(m.text, m.opts || {}, streamCtx);
        } catch (err) {
          if (isCancelled(m.group)) return post({ type: "cancelled", id: m.id });
          if (isMemoryError(err) && modelCache.size > 1) {
            const activeUrl = tts.base;
            while (modelCache.size > 1) {
              const evicted = await evictLruModel(activeUrl);
              if (!evicted) break;
            }
            if (isCancelled(m.group)) return post({ type: "cancelled", id: m.id });
            r = await render(m.text, m.opts || {}, streamCtx);
          } else {
            throw err;
          }
        }
        if (r.cancelled || isCancelled(m.group)) return post({ type: "cancelled", id: m.id });
        if (r.streamed) {
          const emptyWav = new Float32Array(0);
          post({ type: "audio", id: m.id, streamed: true, wav: emptyWav, sr: r.sr, ms: r.ms, norm: r.norm, phones: r.phones, audio_contract: r.audio_contract }, [emptyWav.buffer]);
        } else {
          const wav = r.wav;
          post({ type: "audio", id: m.id, wav, sr: r.sr, ms: r.ms, norm: r.norm, phones: r.phones, audio_contract: r.audio_contract }, [wav.buffer]);
        }
      } catch (err) {
        if (isCancelled(m.group)) return post({ type: "cancelled", id: m.id });
        post({ type: "error", id: m.id, message: String(err && err.message || err) });
      }
    });
  }
};
