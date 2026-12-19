#!/usr/bin/env node
/**
 * Unit tests for multi-part ONNX session disposal, synthesis contracts
 * (eval_clean, audio_contract, expression, lang), GGUF preload gating,
 * and parallel multi-part ONNX loading with monotonic aggregate byte progress.
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";
import { setImmediate as flush } from "node:timers/promises";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DOCS = path.resolve(__dirname, "..", "docs");
const TTS_SRC = fs.readFileSync(path.join(DOCS, "tts.js"), "utf8");
const WORKER_SRC = fs.readFileSync(path.join(DOCS, "sakhiya-worker.js"), "utf8");
const TIERS_JSON = JSON.parse(fs.readFileSync(path.join(DOCS, "tiers.json"), "utf8"));

const STUDIO_CFG = {
  arch: "sakhiya-studio",
  tier: "sakhiya-studio-mini",
  studio_flow: true,
  sample_rate: 24000,
  backbone_file: "mini_backbone.int8.onnx",
  cfm_file: "mini_cfm_4step.fp16.onnx",
  vocos_file: "mini_vocos.fp16.onnx",
  default_steps: 2,
  default_temp: 0.5,
  default_speed: 1.0,
  sway: -0.3,
  high_shelf_db: -3.0,
  high_shelf_hz: 7500,
  speaker_id: 2,
  model_rev: "srev1",
  symbols: ["_", "|", "<s>", "</s>", "k", "a"],
  mel_mean: new Array(100).fill(0),
  mel_std: new Array(100).fill(1),
};

const CHIBI_CFG = {
  arch: "sakhiya-chibi",
  tier: "sakhiya-chibi",
  chibi_sf: true,
  sample_rate: 24000,
  enc_file: "chibi_enc.int8.onnx",
  dec_file: "chibi_dec.int8.onnx",
  default_speed: 1.0,
  default_pitch_range: 1.0,
  model_rev: "crev1",
  symbols: ["_", "|", "<s>", "</s>", ",", "k", "a"],
  phone_ids: [5, 6],
  edge_ids: [2, 3],
  vowel_ids: [6],
  comma_id: 4,
  comma_min_frames: 12,
};

const GGUF_CFG = {
  arch: "sakhiya-v2b",
  tier: "sakhiya-2",
  single_graph: true,
  sample_rate: 24000,
  params: 9710987,
  model_rev: "v2rev1",
  symbols: ["_", "|", "<s>", "</s>", "k", "a"],
};

class MockTensor {
  constructor(type, data, dims) {
    this.type = type;
    this.data = data;
    this.dims = dims;
  }
}

function makeStreamResponse(chunks, contentLength) {
  return {
    ok: true,
    status: 200,
    headers: { get: k => (k.toLowerCase() === "content-length" ? contentLength : "application/octet-stream") },
    body: {
      getReader() {
        let idx = 0;
        return {
          async read() {
            if (idx >= chunks.length) return { done: true, value: undefined };
            const item = chunks[idx++];
            const value = typeof item === "function" ? await item() : item;
            return { done: false, value };
          },
        };
      },
    },
    async arrayBuffer() {
      const resolved = [];
      for (const c of chunks) resolved.push(typeof c === "function" ? await c() : c);
      const total = resolved.reduce((n, b) => n + b.byteLength, 0);
      const out = new Uint8Array(total);
      let off = 0;
      for (const b of resolved) { out.set(b, off); off += b.byteLength; }
      return out.buffer;
    },
  };
}

function createTtsSandbox({ fetchImpl, ggufImpl = null, ortCreateImpl = null, skImpl = null, chibiSfImpl = null, mcImpl = null } = {}) {
  const createdSessions = [];
  const sandbox = {
    console, URL, Promise, Map, Set, Math, BigInt,
    Float32Array, Int32Array, Uint8Array, Uint32Array, BigInt64Array, ArrayBuffer, DataView, Blob,
    performance: { now: () => 0 },
    location: new URL("https://sakhiya.test/"),
    navigator: { hardwareConcurrency: 2 },
    fetch: fetchImpl,
    ort: {
      env: { wasm: { wasmPaths: "", numThreads: 1 } },
      Tensor: MockTensor,
      InferenceSession: {
        async create(bytes, opts) {
          if (ortCreateImpl) return ortCreateImpl(bytes, opts);
          const id = createdSessions.length;
          const sess = {
            id,
            byteLength: bytes.byteLength,
            inputNames: ["tokens", "stress"],
            released: 0,
            async release() { this.released++; },
            async run() { return {}; },
          };
          createdSessions.push(sess);
          return sess;
        },
      },
    },
    SK: skImpl || {
      async normalizeAsync(text) { return text; },
      vocaSymbols() { return { sym: ["<s>", "k", "a", "</s>"], stress: [0, 0, 1, 0] }; },
    },
    ChibiSF: chibiSfImpl || {
      synthesize() { return Float32Array.of(0.1, 0.25, -0.25, 1.4, -1.4); },
    },
  };
  if (ggufImpl) sandbox.SakhiyaGGUF = ggufImpl;
  if (mcImpl) sandbox.MC = mcImpl;
  sandbox.window = sandbox;
  sandbox.self = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(TTS_SRC, sandbox, { filename: "tts.js" });
  return { sandbox, createdSessions };
}

// ---- 1. SakhiyaWeb.disposeSessions() & init() disposal across multi-part ONNX, GGUF, single-graph ONNX fallback, and legacy handles ----
{
  const released = [];
  const disposed = [];
  let ggufAvailable = true;
  let sessionSeq = 0;

  const { sandbox } = createTtsSandbox({
    fetchImpl: async url => {
      const s = String(url);
      if (s.endsWith("sakhiya-studio-mini/config.json")) return { ok: true, async json() { return structuredClone(STUDIO_CFG); } };
      if (s.endsWith("sakhiya-chibi/config.json")) return { ok: true, async json() { return structuredClone(CHIBI_CFG); } };
      if (s.endsWith("sakhiya-2/config.json")) return { ok: true, async json() { return structuredClone(GGUF_CFG); } };
      if (s.endsWith("sakhiya-2-onnx/config.json")) return { ok: true, async json() { return structuredClone(GGUF_CFG); } };
      if (s.endsWith(".gguf") && !ggufAvailable) return { ok: false, status: 404 };
      return { ok: true, async arrayBuffer() { return new Uint8Array([1, 2, 3, 4]).buffer; } };
    },
    ggufImpl: {
      preload() { return Promise.resolve(); },
      async createSession() {
        const id = `gguf_${++sessionSeq}`;
        return {
          _isGGUF: true,
          id,
          inputNames: ["tokens", "stress", "dur_mult"],
          dispose() { disposed.push(id); },
        };
      },
    },
    ortCreateImpl: async () => {
      const id = `onnx_${++sessionSeq}`;
      return {
        id,
        inputNames: ["tokens", "stress"],
        async release() { released.push(id); },
      };
    },
  });

  const tts = new sandbox.SakhiyaWeb();

  // Load Studio Mini (3 ONNX sessions: s_bb, s_cfm, s_voc)
  await tts.init("tiny", "models/sakhiya-studio-mini/");
  const studioIds = [tts.sess.s_bb.id, tts.sess.s_cfm.id, tts.sess.s_voc.id];
  assert.equal(studioIds.length, 3);
  assert.equal(released.length, 0);

  // Re-init with same base + same variant should be a no-op (no disposal)
  await tts.init("tiny", "models/sakhiya-studio-mini/");
  assert.equal(released.length, 0, "No-op init with identical base and variant must not dispose active sessions");

  // Re-init with same base + different variant must release all 3 prior Studio Mini handles
  await tts.init("fp16", "models/sakhiya-studio-mini/");
  assert.deepEqual(released, studioIds, "Re-running init with a new variant must release all prior Studio Mini sessions");
  const studioFp16Ids = [tts.sess.s_bb.id, tts.sess.s_cfm.id, tts.sess.s_voc.id];

  // Switch base to Chibi (2 ONNX sessions: c_enc, c_dec)
  await tts.init("tiny", "models/sakhiya-chibi/");
  assert.deepEqual(released.slice(3), studioFp16Ids, "Switching base from Studio Mini to Chibi must release all 3 Studio Mini sessions");
  const chibiIds = [tts.sess.c_enc.id, tts.sess.c_dec.id];

  // Switch base to GGUF single_graph
  await tts.init("tiny", "models/sakhiya-2/");
  assert.deepEqual(released.slice(6), chibiIds, "Switching from Chibi to GGUF must release c_enc and c_dec");
  const ggufId = tts.sess.single.id;
  assert.equal(tts.sess.single._isGGUF, true);

  // Switch base to ONNX single_graph fallback (GGUF fetch fails -> ONNX fallback)
  ggufAvailable = false;
  await tts.init("tiny", "models/sakhiya-2-onnx/");
  assert.deepEqual(disposed, [ggufId], "Switching from GGUF must call dispose() on GGUF single handle");
  const singleOnnxId = tts.sess.single.id;
  assert.ok(!tts.sess.single._isGGUF);

  // Explicit disposeSessions() releases single-graph ONNX fallback handle
  await tts.disposeSessions();
  assert.equal(released[released.length - 1], singleOnnxId, "disposeSessions must release single-graph ONNX fallback handle");
  assert.deepEqual(Object.keys(tts.sess), []);

  // Per-handle error resilience + legacy keys (encoder, decoder, vocoder, sanskrit)
  const legacyReleased = [];
  tts.sess = {
    s_bb: { async release() { throw new Error("boom"); } },
    encoder: { async release() { legacyReleased.push("encoder"); } },
    decoder: { async release() { legacyReleased.push("decoder"); } },
    vocoder: { async release() { legacyReleased.push("vocoder"); } },
    sanskrit: { async release() { legacyReleased.push("sanskrit"); } },
  };
  await tts.disposeSessions();
  assert.deepEqual(legacyReleased, ["encoder", "decoder", "vocoder", "sanskrit"], "Per-handle error must not block releasing remaining sessions");
  assert.deepEqual(Object.keys(tts.sess), [], "disposeSessions must reset this.sess to {}");
}

// ---- 2. _sayStudio and _sayChibi: eval_clean, audio_contract, expression, and lang ----
{
  const vocaLangs = [];
  const normLangs = [];
  const decPitchRanges = [];
  const rawStudioSignal = new Float32Array(4096);
  for (let i = 0; i < rawStudioSignal.length; i++) {
    // Low-amplitude leading/trailing region (> 432-sample trim pad) + high-frequency content + values exceeding [-1, 1]
    rawStudioSignal[i] = i < 1000 || i >= 3096 ? 0.0001 : (i === 2000 ? 1.5 : (i === 2001 ? -1.4 : 0.25 * Math.cos(i * 1.9)));
  }

  const { sandbox } = createTtsSandbox({
    fetchImpl: async () => ({ ok: true, async json() { return {}; } }),
    skImpl: {
      async normalizeAsync(text, lang) { normLangs.push(lang); return text; },
      vocaSymbols(chunk, lang) { vocaLangs.push(lang); return { sym: ["<s>", "k", "a", "</s>"], stress: [0, 0, 1, 0] }; },
    },
    chibiSfImpl: {
      synthesize() { return Float32Array.of(0.1, 0.25, -0.25, 1.4, -1.4); },
    },
  });

  // 2a. _sayStudio contract
  const studio = new sandbox.SakhiyaWeb();
  studio.cfg = structuredClone(STUDIO_CFG);
  studio.studio = true;
  studio._istftCenter = () => new Float32Array(rawStudioSignal);
  let trimCalls = 0;
  const origTrim = studio._trimEdges.bind(studio);
  studio._trimEdges = (w, sr) => { trimCalls++; return origTrim(w, sr); };
  studio.sess = {
    s_bb: { async run() { return { aco: { dims: [1, 8, 100], data: new Float32Array(800) } }; } },
    s_cfm: { async run() { return { velocity: { data: new Float32Array(800) } }; } },
    s_voc: { async run() { return { real: { data: new Float32Array(513 * 8) }, imag: { data: new Float32Array(513 * 8) } }; } },
  };

  const studioProd = await studio.say("नमस्ते", { eval_clean: false, lang: "sa" });
  const studioTier = TIERS_JSON.manifest_v1.models.find(m => m.id === "sakhiya-studio-mini").audio_contract;
  assert.equal(trimCalls, 1, "Production _sayStudio should trim edges");
  assert.ok(studioProd.wav.length < rawStudioSignal.length, "Production _sayStudio should shorten trimmed silence");
  let prodPeak = 0;
  for (const x of studioProd.wav) prodPeak = Math.max(prodPeak, Math.abs(x));
  assert.ok(Math.abs(prodPeak - 0.90) < 1e-5, `Production _sayStudio should peak-normalize to 0.90, got ${prodPeak}`);
  assert.equal(studioProd.audio_contract.sample_rate_hz, studioTier.sample_rate_hz);
  assert.equal(studioProd.audio_contract.channels, studioTier.channels);
  assert.deepEqual([...studioProd.audio_contract.amplitude_range], studioTier.amplitude_range);
  assert.equal(studioProd.audio_contract.eval_clean, false);
  assert.equal(studioProd.audio_contract.peak_norm, 0.90);
  assert.equal(vocaLangs[0], "sa", "_sayStudio must forward opt.lang to SK.vocaSymbols");
  assert.equal(normLangs[0], "sa", "_sayStudio must forward opt.lang to SK.normalizeAsync");

  trimCalls = 0;
  const studioClean = await studio.say("नमस्ते", { eval_clean: true });
  assert.equal(trimCalls, 0, "eval_clean _sayStudio must skip _trimEdges");
  assert.equal(studioClean.wav.length, rawStudioSignal.length, "eval_clean _sayStudio must preserve untrimmed length");
  assert.equal(studioClean.wav[0], rawStudioSignal[0], "eval_clean _sayStudio must skip edge fade-in");
  assert.equal(studioClean.wav[2000], 1.0, "eval_clean _sayStudio must clamp +1.5 to +1.0");
  assert.equal(studioClean.wav[2001], -1.0, "eval_clean _sayStudio must clamp -1.4 to -1.0");
  assert.ok(Math.abs(studioClean.wav[1500] - rawStudioSignal[1500]) < 1e-6, "eval_clean _sayStudio must skip high-shelf filter and peak norm");
  assert.equal(studioClean.audio_contract.eval_clean, true);
  assert.equal(studioClean.audio_contract.peak_norm, null);
  assert.equal(vocaLangs[1], "ne", "_sayStudio must default lang to 'ne'");

  // 2b. _sayChibi contract
  const chibi = new sandbox.SakhiyaWeb();
  chibi.cfg = structuredClone(CHIBI_CFG);
  chibi.chibi = true;
  chibi.sess = {
    c_enc: {
      async run() {
        return {
          hidden: { dims: [1, 4, 2], data: new Float32Array(8).fill(0.5) },
          dur_log: { data: Float32Array.of(1.0, 1.0, 1.0, 1.0) },
          pause_logit: { data: Float32Array.of(1.0, 1.0, 1.0, 1.0) },
        };
      },
    },
    c_dec: {
      async run(feeds) {
        decPitchRanges.push(feeds.pitch_range.data[0]);
        return {
          h_coeffs: { data: new Float32Array(10) },
          n_coeffs: { data: new Float32Array(10) },
          f0_hz: { data: new Float32Array(10) },
        };
      },
    },
  };

  const chibiProd = await chibi.say("नमस्ते", { eval_clean: false, expression: 1.65, lang: "en" });
  const chibiTier = TIERS_JSON.manifest_v1.models.find(m => m.id === "sakhiya-chibi").audio_contract;
  let chibiProdPeak = 0;
  for (const x of chibiProd.wav) chibiProdPeak = Math.max(chibiProdPeak, Math.abs(x));
  assert.ok(Math.abs(chibiProdPeak - 0.90) < 1e-5, `Production _sayChibi should peak-normalize to 0.90, got ${chibiProdPeak}`);
  assert.equal(chibiProd.audio_contract.sample_rate_hz, chibiTier.sample_rate_hz);
  assert.equal(chibiProd.audio_contract.channels, chibiTier.channels);
  assert.deepEqual([...chibiProd.audio_contract.amplitude_range], chibiTier.amplitude_range);
  assert.equal(chibiProd.audio_contract.eval_clean, false);
  assert.equal(chibiProd.audio_contract.peak_norm, 0.90);
  assert.ok(Math.abs(decPitchRanges[0] - 1.65) < 1e-6, "_sayChibi must honor opt.expression");
  assert.equal(vocaLangs[2], "en", "_sayChibi must forward opt.lang to SK.vocaSymbols");

  const chibiClean = await chibi.say("नमस्ते", { eval_clean: true, pitch_scale: 1.35 });
  assert.deepEqual([...chibiClean.wav], [0.10000000149011612, 0.25, -0.25, 1, -1], "eval_clean _sayChibi must skip peak norm and clamp to [-1, 1]");
  assert.equal(chibiClean.audio_contract.eval_clean, true);
  assert.equal(chibiClean.audio_contract.peak_norm, null);
  assert.ok(Math.abs(decPitchRanges[1] - 1.35) < 1e-6, "_sayChibi must fall back to opt.pitch_scale when opt.expression is omitted");
  assert.equal(vocaLangs[3], "ne", "_sayChibi must default lang to 'ne'");
}

// ---- 3. Worker lifecycle: GGUF preload gating, multi-part disposal on switchModel, expression + audio_contract forwarding ----
{
  const posted = [];
  const released = [];
  const disposed = [];
  const preloadCalls = [];
  const decPitchRanges = [];
  let sessionSeq = 0;

  const workerEnv = vm.createContext({
    console, URL, Promise, Map, Set, Math, BigInt,
    Float32Array, Int32Array, Uint8Array, Uint32Array, BigInt64Array, ArrayBuffer, DataView, Blob,
    performance: { now: () => 0 },
    location: new URL("https://example.org/"),
    navigator: { hardwareConcurrency: 2 },
    postMessage(msg) { posted.push(msg); },
    importScripts() {
      workerEnv.SK = {
        load() { return Promise.resolve(); },
        expand(t) { return t; },
        async normalizeAsync(t) { return t; },
        vocaSymbols() { return { sym: ["<s>", "k", "a", "</s>"], stress: [0, 0, 1, 0] }; },
      };
      workerEnv.MC = {
        registerModel() {},
        async get() { return new Uint8Array([1, 2, 3, 4]).buffer; },
      };
      workerEnv.ort = {
        env: { wasm: { wasmPaths: "", numThreads: 1 } },
        Tensor: MockTensor,
        InferenceSession: {
          async create() {
            const id = `w_onnx_${++sessionSeq}`;
            return {
              id,
              inputNames: ["tokens", "stress"],
              async release() { released.push(id); },
              async run(feeds) {
                if (feeds.pitch_range) {
                  decPitchRanges.push(feeds.pitch_range.data[0]);
                  return { h_coeffs: { data: new Float32Array(10) }, n_coeffs: { data: new Float32Array(10) }, f0_hz: { data: new Float32Array(10) } };
                }
                if (feeds.tokens && feeds.stress && !feeds.speaker) {
                  return {
                    hidden: { dims: [1, 4, 2], data: new Float32Array(8).fill(0.5) },
                    dur_log: { data: Float32Array.of(1.0, 1.0, 1.0, 1.0) },
                    pause_logit: { data: Float32Array.of(1.0, 1.0, 1.0, 1.0) },
                  };
                }
                if (feeds.speaker) return { aco: { dims: [1, 4, 100], data: new Float32Array(400) } };
                if (feeds.x_t) return { velocity: { data: new Float32Array(400) } };
                return { real: { data: new Float32Array(513 * 4) }, imag: { data: new Float32Array(513 * 4) } };
              },
            };
          },
        },
      };
      workerEnv.ChibiSF = {
        synthesize() { return Float32Array.of(0.2, -0.2, 0.3, -0.3); },
      };
      workerEnv.SakhiyaGGUF = {
        preload(wasmBase) {
          preloadCalls.push(wasmBase);
          return Promise.resolve({ wasmBase });
        },
        async createSession() {
          const id = `w_gguf_${++sessionSeq}`;
          return {
            _isGGUF: true,
            id,
            inputNames: ["tokens", "stress", "dur_mult"],
            dispose() { disposed.push(id); },
            async run() { return { audio: { data: Float32Array.of(0.1, -0.1) } }; },
          };
        },
      };
      vm.runInContext(TTS_SRC, workerEnv, { filename: "tts.js" });
    },
    fetch(url) {
      const s = String(url);
      if (s.includes("sakhiya-studio-mini/config.json")) return Promise.resolve({ ok: true, async json() { return structuredClone(STUDIO_CFG); } });
      if (s.includes("sakhiya-chibi/config.json")) return Promise.resolve({ ok: true, async json() { return structuredClone(CHIBI_CFG); } });
      if (s.includes("sakhiya-2/config.json") || s.includes("micro-am2/config.json")) {
        return Promise.resolve({ ok: true, async json() { return structuredClone(GGUF_CFG); } });
      }
      return Promise.resolve({ ok: true, async arrayBuffer() { return new Uint8Array([1, 2, 3, 4]).buffer; } });
    },
  });
  workerEnv.self = workerEnv;
  workerEnv.window = workerEnv;
  vm.runInContext(WORKER_SRC, workerEnv, { filename: "sakhiya-worker.js" });

  // Cold init on Studio Mini: zero GGUF preload calls
  workerEnv.onmessage({ data: { type: "init", id: 1, base: "https://example.org/", ort: "https://ort.test/", v: "107", modelUrl: "https://example.org/models/sakhiya-studio-mini/" } });
  await flush();
  await flush();
  assert.ok(posted.some(m => m.type === "ready" && m.id === 1), "Studio Mini cold init must succeed");
  assert.equal(preloadCalls.length, 0, "Cold init on sakhiya-studio-mini must NOT call SakhiyaGGUF.preload");

  // Speak on Studio Mini with eval_clean: true -> audio_contract forwarded
  workerEnv.onmessage({ data: { type: "speak", id: 2, text: "नमस्ते", opts: { eval_clean: true }, group: 1 } });
  await flush();
  await flush();
  const studioAudio = posted.find(m => m.type === "audio" && m.id === 2);
  assert.ok(studioAudio && studioAudio.audio_contract, "Worker must forward audio_contract on Studio Mini");
  assert.equal(studioAudio.audio_contract.eval_clean, true);
  assert.equal(studioAudio.audio_contract.peak_norm, null);

  // Switch to Chibi -> releases all 3 Studio Mini ONNX sessions, still zero GGUF preload calls
  workerEnv.onmessage({ data: { type: "switchModel", id: 3, modelUrl: "https://example.org/models/sakhiya-chibi/" } });
  await flush();
  await flush();
  assert.ok(posted.some(m => m.type === "ready" && m.id === 3));
  assert.equal(released.length, 3, "Switching away from Studio Mini must release all 3 ONNX sessions");
  assert.equal(preloadCalls.length, 0, "Switching to sakhiya-chibi must NOT call SakhiyaGGUF.preload");

  // Speak on Chibi with two different expression values -> pitch_range changes and audio_contract forwarded
  workerEnv.onmessage({ data: { type: "speak", id: 4, text: "नमस्ते", opts: { expression: 0.6 }, group: 2 } });
  workerEnv.onmessage({ data: { type: "speak", id: 5, text: "नमस्ते", opts: { expression: 1.8, eval_clean: true }, group: 2 } });
  await flush();
  await flush();
  assert.deepEqual(decPitchRanges.map(v => Number(v.toFixed(2))), [0.6, 1.8], "Worker expression option must change Chibi pitch_range");
  const chibiAudio = posted.find(m => m.type === "audio" && m.id === 5);
  assert.ok(chibiAudio && chibiAudio.audio_contract && chibiAudio.audio_contract.eval_clean === true);

  // Switch to GGUF tier -> releases both Chibi ONNX sessions and triggers GGUF preload once
  workerEnv.onmessage({ data: { type: "switchModel", id: 6, modelUrl: "https://example.org/models/sakhiya-2/" } });
  await flush();
  await flush();
  assert.ok(posted.some(m => m.type === "ready" && m.id === 6));
  assert.equal(released.length, 5, "Switching away from Chibi must release c_enc and c_dec (total 5 ONNX releases)");
  assert.deepEqual(preloadCalls.filter(Boolean), ["https://example.org/wasm/"], "Switching to GGUF single_graph tier must call SakhiyaGGUF.preload(base + 'wasm/') once");

  // Switch to another GGUF tier -> disposes previous GGUF session and does NOT re-preload WASM from worker
  workerEnv.onmessage({ data: { type: "switchModel", id: 7, modelUrl: "https://example.org/models/micro-am2/" } });
  await flush();
  await flush();
  assert.ok(posted.some(m => m.type === "ready" && m.id === 7));
  assert.equal(disposed.length, 1, "Switching away from GGUF must call dispose() on prior GGUF session");
  assert.equal(preloadCalls.filter(Boolean).length, 1, "Subsequent GGUF switchModel must not re-preload WASM from worker");
}

// ---- 4. Parallel multi-part ONNX fetch and monotonic aggregate byte progress ----
{
  const startedFetches = [];
  const gates = {};
  const makeGate = key => new Promise(resolve => { gates[key] = resolve; });

  const { sandbox } = createTtsSandbox({
    fetchImpl: async url => {
      const s = String(url);
      if (s.endsWith("config.json")) return { ok: true, async json() { return structuredClone(STUDIO_CFG); } };
      startedFetches.push(s);
      if (s.includes("mini_backbone")) {
        await makeGate("bb_hdr");
        return makeStreamResponse([
          async () => { await makeGate("bb_c1"); return new Uint8Array(100); },
          async () => { await makeGate("bb_c2"); return new Uint8Array(200); },
        ], "300");
      }
      if (s.includes("mini_cfm")) {
        await makeGate("cfm_hdr");
        return makeStreamResponse([
          async () => { await makeGate("cfm_c1"); return new Uint8Array(250); },
          async () => { await makeGate("cfm_c2"); return new Uint8Array(250); },
        ], "500");
      }
      if (s.includes("mini_vocos")) {
        await makeGate("voc_hdr");
        return makeStreamResponse([
          async () => { await makeGate("voc_c1"); return new Uint8Array(200); },
        ], "200");
      }
      throw new Error("Unexpected URL: " + s);
    },
  });

  const progressEvents = [];
  const tts = new sandbox.SakhiyaWeb();
  const initP = tts.init("tiny", "models/sakhiya-studio-mini/", p => progressEvents.push({ ...p }));
  await flush();
  await flush();

  // All 3 ONNX part fetches must have started concurrently before any header resolves
  assert.equal(startedFetches.length, 3, `Expected all 3 ONNX parts to start fetching concurrently, got ${startedFetches.length}`);

  // Resolve headers and chunks in interleaved order
  gates.bb_hdr();
  await flush();
  gates.bb_c1();
  await flush();
  // Before all 3 totals are known, aggregate total must remain 0 so progress never looks prematurely done
  assert.ok(progressEvents.every(e => e.total === 0), "Aggregate total must stay 0 until all parts report total bytes");

  gates.cfm_hdr();
  gates.voc_hdr();
  await flush();
  gates.cfm_c1();
  await flush();
  gates.voc_c1();
  await flush();
  gates.bb_c2();
  await flush();
  gates.cfm_c2();
  await initP;

  assert.ok(progressEvents.length >= 4, "Expected multiple aggregate progress events");
  for (let i = 1; i < progressEvents.length; i++) {
    assert.ok(
      progressEvents[i].loaded >= progressEvents[i - 1].loaded,
      `Aggregate loaded bytes must be monotonic: ${progressEvents[i - 1].loaded} -> ${progressEvents[i].loaded}`
    );
    assert.ok(
      progressEvents[i].total >= progressEvents[i - 1].total,
      `Aggregate total bytes must be monotonic: ${progressEvents[i - 1].total} -> ${progressEvents[i].total}`
    );
    if (progressEvents[i].total > 0) {
      assert.ok(progressEvents[i].loaded <= progressEvents[i].total, "Aggregate loaded must not exceed total");
    }
  }
  const last = progressEvents[progressEvents.length - 1];
  assert.equal(last.loaded, 1000, "Final aggregate loaded bytes must equal sum of all 3 parts");
  assert.equal(last.total, 1000, "Final aggregate total bytes must equal sum of all 3 parts");
  assert.equal(last.cached, false, "Network-fetched parts must report cached: false");
}

// ---- 5. Cached multi-part ONNX aggregate progress (all cached vs mixed) ----
{
  const cachedMap = new Map([
    ["models/sakhiya-chibi/chibi_enc.int8.onnx?rev=crev1", { bytes: 400, cached: true }],
    ["models/sakhiya-chibi/chibi_dec.int8.onnx?rev=crev1", { bytes: 600, cached: true }],
  ]);
  const { sandbox } = createTtsSandbox({
    fetchImpl: async url => {
      if (String(url).endsWith("config.json")) return { ok: true, async json() { return structuredClone(CHIBI_CFG); } };
      throw new Error("Unexpected fetch: " + url);
    },
    mcImpl: {
      async get(url, _warming, onProgress) {
        const entry = cachedMap.get(url);
        if (onProgress) onProgress({ loaded: entry.bytes, total: entry.bytes, cached: entry.cached, url });
        return new Uint8Array(entry.bytes).buffer;
      },
    },
  });

  const events = [];
  const tts = new sandbox.SakhiyaWeb();
  await tts.init("tiny", "models/sakhiya-chibi/", p => events.push({ ...p }));
  const finalEvt = events[events.length - 1];
  assert.equal(finalEvt.loaded, 1000);
  assert.equal(finalEvt.total, 1000);
  assert.equal(finalEvt.cached, true, "All-cached multi-part load must report cached: true");
}

console.log("PASS: multi-part ONNX disposal, synthesis contracts, GGUF preload gating, and parallel aggregate progress tests succeeded.");
