#!/usr/bin/env node
/**
 * Comprehensive regression tests for Sakhiya Laya GGUF v3 WASM SIMD128 runtime,
 * docs/gguf_session.js Laya adapter, and docs/tts.js GGUF-first + ONNX-fallback wiring:
 *   1. Every Laya model with a GGUF (found by its config.json) loads & synthesizes cleanly.
 *   2. Concurrent multi-session isolation: sakhiya-laya + sakhiya-laya-en + nano in a single WASM instance
 *      produce bit-identical audio to isolated single-session runs.
 *   3. dispose() frees the handle and rejects subsequent synthesizeChunk()/encode()/decode() calls.
 *   4. Input length validation throws RangeError before calling _malloc.
 *   5. OOM protection: _malloc returning 0 throws without corrupting heap address 0 and frees prior allocs.
 *   6. Malformed/truncated GGUF buffers fail cleanly (throw, never crash or leak).
 *   7. Engine choice: relaxed-SIMD build where supported, plain build otherwise or when it will not start, ?v= on all URLs.
 *   8. SakhiyaWeb.init + _sayLaya skips _ensureOrt() when Laya GGUF succeeds and falls back to ONNX on 404.
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import zlib from "node:zlib";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import { performance as nodePerf } from "node:perf_hooks";
import { Worker as NodeWorker } from "node:worker_threads";

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DOCS = path.resolve(__dirname, "..", "docs");

const GGUF_SESSION_SRC = fs.readFileSync(path.join(DOCS, "gguf_session.js"), "utf-8");
const TTS_SRC = fs.readFileSync(path.join(DOCS, "tts.js"), "utf-8");
const WORKER_SRC = fs.readFileSync(path.join(DOCS, "sakhiya-worker.js"), "utf-8");
const WASM_JS_SRC = fs.readFileSync(path.join(DOCS, "wasm", "sakhiya_laya_wasm.js"), "utf-8");
const WASM_BIN = fs.readFileSync(path.join(DOCS, "wasm", "sakhiya_laya_wasm.wasm"));

const CONFIGS = Object.fromEntries(
  fs.readdirSync(path.join(DOCS, "models"))
    .map(t => [t, path.join(DOCS, "models", t, "config.json")])
    .filter(([, p]) => fs.existsSync(p))
    .map(([t, p]) => [t, JSON.parse(fs.readFileSync(p, "utf-8"))])
    .filter(([, c]) => c.enc_file && c.dec_file && c.gguf_file)
);
const TIERS = Object.keys(CONFIGS);
const GGUF_BYTES = Object.fromEntries(
  TIERS.map(t => [t, fs.readFileSync(path.join(DOCS, "models", t, CONFIGS[t].gguf_file))])
);
const NE_TOKENS = Int32Array.from([2, 28, 45, 33, 45, 39, 24, 49, 1, 4, 1, 40, 50, 3]);
const EN_TOKENS = Int32Array.from([1, 62, 43, 66, 93, 5, 3, 69, 89, 66, 51, 6, 2]);

function createWasmFactory() {
  return new Function("require", "__dirname", "__filename", WASM_JS_SRC + "\nreturn SakhiyaLayaWasm;")(
    require,
    path.join(DOCS, "wasm"),
    path.join(DOCS, "wasm", "sakhiya_laya_wasm.js")
  );
}

function makeSandbox(extra = {}) {
  const sb = {
    window: null,
    self: null,
    globalThis: null,
    console,
    Uint8Array,
    Int16Array,
    Int32Array,
    Float32Array,
    BigInt,
    BigInt64Array,
    RangeError,
    Error,
    Math,
    JSON,
    Map,
    Set,
    Array,
    Object,
    Number,
    String,
    Boolean,
    Promise,
    Date,
    performance: { now: () => Date.now() },
    encodeURIComponent,
    setTimeout,
    clearTimeout,
    ...extra,
  };
  sb.window = sb;
  sb.self = sb;
  sb.globalThis = sb;
  vm.createContext(sb);
  vm.runInContext(GGUF_SESSION_SRC, sb, { filename: "gguf_session.js" });
  return sb;
}

function assertArraysEqual(a, b, label) {
  assert.equal(a.length, b.length, `${label}: length mismatch ${a.length} vs ${b.length}`);
  for (let i = 0; i < a.length; i++) {
    assert.equal(a[i], b[i], `${label}: diverged at sample ${i}: ${a[i]} vs ${b[i]}`);
  }
}

async function testAllTiersAndIsolation() {
  const factory = createWasmFactory();
  const sb = makeSandbox({ SakhiyaLayaWasm: () => factory({ wasmBinary: WASM_BIN }) });

  // Isolated baselines for sakhiya-laya, sakhiya-laya-en, nano
  const baselines = {};
  for (const tier of TIERS) {
    const f = createWasmFactory();
    const s = makeSandbox({ SakhiyaLayaWasm: () => f({ wasmBinary: WASM_BIN }) });
    const sess = await s.SakhiyaGGUF.createLayaSession(GGUF_BYTES[tier]);
    const toks = CONFIGS[tier].lang === "en" ? EN_TOKENS : NE_TOKENS;
    const out = sess.synthesizeChunk({ tokens: toks, seed: 42 });
    assert.ok(out.wav.length > 0, `${tier}: expected non-empty audio`);
    assert.equal(out.durations.length, toks.length, `${tier}: durations length mismatch`);
    assert.ok(out.hiss.length > 0, `${tier}: expected non-empty hiss mask`);
    let finite = true;
    for (let i = 0; i < out.wav.length; i++) if (!Number.isFinite(out.wav[i])) { finite = false; break; }
    assert.ok(finite, `${tier}: audio must contain only finite samples`);
    if (["sakhiya-laya", "sakhiya-laya-en", "nano"].includes(tier)) baselines[tier] = out.wav;
    sess.dispose();
    assert.equal(sess.disposed, true);
  }

  // Concurrent multi-session isolation inside a single WASM instance
  const sLaya = await sb.SakhiyaGGUF.createLayaSession(GGUF_BYTES["sakhiya-laya"]);
  const sEn = await sb.SakhiyaGGUF.createLayaSession(GGUF_BYTES["sakhiya-laya-en"]);
  const sNano = await sb.SakhiyaGGUF.createLayaSession(GGUF_BYTES["nano"]);
  assert.notEqual(sLaya._handle, sEn._handle);
  assert.notEqual(sEn._handle, sNano._handle);

  const oNano = sNano.synthesizeChunk({ tokens: NE_TOKENS, seed: 42 });
  const oEn = sEn.synthesizeChunk({ tokens: EN_TOKENS, seed: 42 });
  const oLaya = sLaya.synthesizeChunk({ tokens: NE_TOKENS, seed: 42 });

  assertArraysEqual(oLaya.wav, baselines["sakhiya-laya"], "concurrent sakhiya-laya");
  assertArraysEqual(oEn.wav, baselines["sakhiya-laya-en"], "concurrent sakhiya-laya-en");
  assertArraysEqual(oNano.wav, baselines["nano"], "concurrent nano");

  // Encode/decode direct API check
  const enc = sNano.encode({ tokens: NE_TOKENS });
  assert.equal(enc.hidden.length, NE_TOKENS.length * sNano.getChannels());
  assert.equal(enc.dur_log.length, NE_TOKENS.length);
  const T = 8;
  const dec = sNano.decode({
    expandedHidden: new Float32Array(T * enc.channels),
    frameFeat: new Float32Array(T * 3),
    vowelMask: new Float32Array(T).fill(1),
    pitchRange: 1.0,
  });
  assert.equal(dec.f0_hz.length, T);

  // Dispose sakhiya-laya; others keep working
  sLaya.dispose();
  assert.throws(() => sLaya.synthesizeChunk({ tokens: NE_TOKENS }), /disposed/i);
  assert.throws(() => sLaya.encode({ tokens: NE_TOKENS }), /disposed/i);
  const oEnAfter = sEn.synthesizeChunk({ tokens: EN_TOKENS, seed: 42 });
  assertArraysEqual(oEnAfter.wav, baselines["sakhiya-laya-en"], "sakhiya-laya-en after sibling dispose");
  sEn.dispose();
  sNano.dispose();

  // Malformed GGUF rejection
  const fBad = createWasmFactory();
  const sBad = makeSandbox({ SakhiyaLayaWasm: () => fBad({ wasmBinary: WASM_BIN }) });
  await assert.rejects(() => sBad.SakhiyaGGUF.createLayaSession(new Uint8Array([1, 2, 3, 4])), /parse/i);
  await assert.rejects(() => sBad.SakhiyaGGUF.createLayaSession(new Uint8Array(0)), /empty/i);
}

async function testValidationOomAndVersioning() {
  let mallocCalls = 0, failFrom = Infinity;
  const heapU8 = new Uint8Array(65536);
  const heap32 = new Int32Array(heapU8.buffer);
  const heapF32 = new Float32Array(heapU8.buffer);
  heap32[0] = 0x12345678;
  const freed = [];
  const mockMod = {
    HEAPU8: heapU8,
    HEAP32: heap32,
    HEAPF32: heapF32,
    _malloc() { mallocCalls++; return mallocCalls >= failFrom ? 0 : 1024 + mallocCalls * 256; },
    _free(p) { freed.push(p); },
    _sl_create_from_buffer: () => 1,
    _sl_destroy: () => {},
    _sl_get_sample_rate: () => 24000,
    _sl_get_channels: () => 64,
  };
  const sb = makeSandbox({ SakhiyaLayaWasm: async () => mockMod });
  const sess = await sb.SakhiyaGGUF.createLayaSession(new Uint8Array([1, 2, 3, 4]));

  mallocCalls = 0;
  assert.throws(() => sess.synthesizeChunk({ tokens: new Int32Array([2, 3, 4]), stress: new Int32Array([0]) }), /stress/i);
  assert.equal(mallocCalls, 0, "_malloc must not be called on mismatched stress length");

  mallocCalls = 0;
  freed.length = 0;
  failFrom = 2;
  assert.throws(() => sess.synthesizeChunk({ tokens: new Int32Array([2, 3, 4]) }), /out of memory/i);
  assert.equal(heap32[0], 0x12345678, "Heap address 0 must not be corrupted on OOM");
  assert.equal(freed.length, 1, "First allocation must be freed when second _malloc returns 0");
  sess.dispose();

  // Bad controls must fail cleanly instead of reading outside the engine's tables, and must not poison later calls.
  const real = createWasmFactory();
  const sbReal = makeSandbox({ SakhiyaLayaWasm: () => real({ wasmBinary: WASM_BIN }) });
  const s2 = await sbReal.SakhiyaGGUF.createLayaSession(GGUF_BYTES["nano"]);
  const before = s2.synthesizeChunk({ tokens: NE_TOKENS, seed: 42 }).wav.slice();
  const mod = await sbReal.SakhiyaGGUF.getLayaModule();
  const pTok = mod._malloc(NE_TOKENS.length * 4);
  mod.HEAP32.set(Int32Array.from(NE_TOKENS), pTok >> 2);
  for (const [speed, pause, pitch] of [[NaN, 1, 1], [1, NaN, 1], [1, 1, NaN], [1, 1, Infinity]]) {
    const r = mod._sl_synthesize_chunk(s2._handle, pTok, 0, NE_TOKENS.length, speed, pause, pitch, 42, -1, -1, 0);
    assert.ok(r < 0, `speed=${speed} pause=${pause} pitch=${pitch} must be rejected`);
  }
  mod._free(pTok);
  assert.deepEqual(s2.synthesizeChunk({ tokens: NE_TOKENS, seed: 42 }).wav, before);
  s2.dispose();
}

// Relaxed-SIMD browsers get the relaxed build, others the plain one, and a relaxed build that will not start falls back.
async function testEngineSelection() {
  const BASE = "https://cdn.example/sakhiya/wasm/";
  const run = async (relaxed, relaxedStarts) => {
    const loaded = [], located = [];
    const sb = makeSandbox({
      SAKHIYA_BASE: "https://cdn.example/sakhiya/",
      SAKHIYA_VERSION: "110",
      WebAssembly: { validate: () => relaxed },
      console: { ...console, warn() {} },
      importScripts(url) {
        loaded.push(url);
        const name = url.match(/([a-z_]+)\.js/)[1];
        sb.SakhiyaLayaWasm = async (opts) => {
          located.push(opts.locateFile(name + ".wasm"));
          if (name.endsWith("_relaxed") && !relaxedStarts) throw new Error("compile failed");
          return { HEAPU8: new Uint8Array(64), _malloc: () => 8, _free: () => {}, _sl_create_from_buffer: () => 1, _sl_destroy: () => {} };
        };
      },
    });
    await sb.SakhiyaGGUF.preloadLaya();
    (await sb.SakhiyaGGUF.createLayaSession(new Uint8Array([1, 2, 3, 4]))).dispose();
    return { loaded, located };
  };
  const files = (name) => ({ loaded: [`${BASE}${name}.js?v=110`], located: [`${BASE}${name}.wasm?v=110`] });
  const plain = files("sakhiya_laya_wasm"), fast = files("sakhiya_laya_wasm_relaxed");
  assert.deepEqual(await run(false, true), plain);
  assert.deepEqual(await run(true, true), fast);
  assert.deepEqual(await run(true, false), {
    loaded: [...fast.loaded, ...plain.loaded],
    located: [...fast.located, ...plain.located],
  });
}

// The relaxed build speaks the same audio as the plain one, up to float rounding.
async function testRelaxedBuildMatchesPlain() {
  if (!makeSandbox({ WebAssembly }).SakhiyaGGUF.hasRelaxedSimd()) return;
  const src = fs.readFileSync(path.join(DOCS, "wasm", "sakhiya_laya_wasm_relaxed.js"), "utf-8");
  const bin = fs.readFileSync(path.join(DOCS, "wasm", "sakhiya_laya_wasm_relaxed.wasm"));
  const relaxed = new Function("require", "__dirname", "__filename", src + "\nreturn SakhiyaLayaWasm;")(
    require, path.join(DOCS, "wasm"), path.join(DOCS, "wasm", "sakhiya_laya_wasm_relaxed.js"));
  const plain = createWasmFactory();
  for (const tier of TIERS) {
    const toks = CONFIGS[tier].lang === "en" ? EN_TOKENS : NE_TOKENS;
    const outs = [];
    for (const make of [() => plain({ wasmBinary: WASM_BIN }), () => relaxed({ wasmBinary: bin })]) {
      const sess = await makeSandbox({ SakhiyaLayaWasm: make }).SakhiyaGGUF.createLayaSession(GGUF_BYTES[tier]);
      outs.push(sess.synthesizeChunk({ tokens: toks, seed: 42 }));
      sess.dispose();
    }
    assert.deepEqual([...outs[1].durations], [...outs[0].durations], `${tier}: durations`);
    let sig = 0, err = 0;
    for (let i = 0; i < outs[0].wav.length; i++) {
      sig += outs[0].wav[i] ** 2;
      err += (outs[0].wav[i] - outs[1].wav[i]) ** 2;
    }
    assert.ok(10 * Math.log10(sig / Math.max(err, 1e-30)) > 50, `${tier}: relaxed build differs`);
  }
}

async function testTtsJsGgufFirstAndOnnxFallback() {
  const cfg = JSON.parse(fs.readFileSync(path.join(DOCS, "models", "nano", "config.json"), "utf-8"));
  const gguf = GGUF_BYTES["nano"];
  const factory = createWasmFactory();

  // Case 1: GGUF succeeds -> _ensureOrt() is NEVER called, _sayLaya synthesizes via WASM GGUF
  let ortCalls = 0, fetchedUrls = [];
  const sb1 = makeSandbox({
    SakhiyaLayaWasm: () => factory({ wasmBinary: WASM_BIN }),
    SK: {
      normalizeAsync: async (t) => t,
      vocaSymbols: () => ({ sym: ["<s>", "n", "ʌ", "m", "ʌ", "s", "t̪", "e", "</s>"], stress: [0, 0, 1, 0, 0, 0, 0, 1, 0] }),
    },
    MC: { registerModel() {}, async get(url) { fetchedUrls.push(String(url)); return gguf.buffer.slice(gguf.byteOffset, gguf.byteOffset + gguf.byteLength); } },
    fetch: async (url) => {
      fetchedUrls.push(String(url));
      if (String(url).includes("config.json")) return { ok: true, json: async () => structuredClone(cfg) };
      return { ok: true, arrayBuffer: async () => gguf.buffer.slice(gguf.byteOffset, gguf.byteOffset + gguf.byteLength) };
    },
    URL,
  });
  vm.runInContext(TTS_SRC, sb1, { filename: "tts.js" });
  const eng1 = new sb1.SakhiyaWeb();
  eng1._ensureOrt = async () => { ortCalls++; throw new Error("ORT must not be loaded when Laya GGUF succeeds"); };
  await eng1.init("tiny", "https://example.org/models/nano/");
  assert.equal(ortCalls, 0, "_ensureOrt must NOT be called when Laya GGUF loads");
  assert.ok(eng1.sess.laya_gguf && eng1.sess.laya_gguf._isLayaGGUF, "Expected laya_gguf session");
  const r1 = await eng1.say("नमस्ते", { lang: "ne", eval_clean: true });
  assert.ok(r1.wav.length > 0, "Expected non-empty waveform from _sayLaya GGUF path");
  const layaSess1 = eng1.sess.laya_gguf;
  await eng1.disposeSessions();
  assert.equal(layaSess1.disposed, true, "disposeSessions() must dispose laya_gguf session");
  assert.equal(eng1.sess.laya_gguf, undefined, "disposeSessions() must clear sess.laya_gguf");

  // Case 2: GGUF returns 404 -> falls back cleanly to dual ONNX + _ensureOrt()
  let ortFallbackCalls = 0;
  const mockEnc = { inputNames: ["tokens", "stress"], run: async () => ({}), release: async () => {} };
  const mockDec = { inputNames: ["expanded_hidden"], run: async () => ({}), release: async () => {} };
  const sb2 = makeSandbox({
    SakhiyaLayaWasm: () => factory({ wasmBinary: WASM_BIN }),
    ort: {
      env: { wasm: {} },
      InferenceSession: { create: async (_b, _o) => (mockEnc._used ? mockDec : (mockEnc._used = true, mockEnc)) },
    },
    SK: { normalizeAsync: async (t) => t },
    MC: {
      registerModel() {},
      async get(url) {
        if (String(url).includes(".gguf")) throw new Error("HTTP 404");
        return new Uint8Array([1, 2, 3, 4]).buffer;
      },
    },
    fetch: async (url) => {
      if (String(url).includes("config.json")) return { ok: true, json: async () => structuredClone(cfg) };
      if (String(url).includes(".gguf")) return { ok: false, status: 404 };
      return { ok: true, arrayBuffer: async () => new Uint8Array([1, 2, 3, 4]).buffer };
    },
    URL,
  });
  vm.runInContext(TTS_SRC, sb2, { filename: "tts.js" });
  const eng2 = new sb2.SakhiyaWeb();
  eng2._ensureOrt = async () => { ortFallbackCalls++; };
  await eng2.init("tiny", "https://example.org/models/nano/");
  assert.equal(ortFallbackCalls, 1, "Fallback to ONNX must call _ensureOrt() once when GGUF 404s");
  assert.ok(eng2.sess.c_enc && eng2.sess.c_dec, "Fallback must create c_enc and c_dec sessions");
  assert.equal(eng2.sess.laya_gguf, undefined, "Failed laya_gguf must not remain attached");
  await eng2.disposeSessions();
}

function cosineSimilarity(a, b) {
  assert.equal(a.length, b.length, `cosine length mismatch: ${a.length} vs ${b.length}`);
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / Math.max(Math.sqrt(na * nb), 1e-30);
}

async function testMasterAudioValidationAndOom() {
  let mallocCalls = 0, failFrom = Infinity;
  const heapU8 = new Uint8Array(65536);
  const heap32 = new Int32Array(heapU8.buffer);
  const heapF32 = new Float32Array(heapU8.buffer);
  heap32[0] = 0x12345678;
  const freed = [];
  const mockMod = {
    HEAPU8: heapU8,
    HEAP32: heap32,
    HEAPF32: heapF32,
    _malloc() { mallocCalls++; return mallocCalls >= failFrom ? 0 : 1024 + mallocCalls * 256; },
    _free(p) { freed.push(p); },
    _sl_create_from_buffer: () => 1,
    _sl_destroy: () => {},
    _sl_get_sample_rate: () => 24000,
    _sl_get_channels: () => 64,
    _sl_master_audio: () => 0,
  };
  const sb = makeSandbox({ SakhiyaLayaWasm: async () => mockMod });
  const sess = await sb.SakhiyaGGUF.createLayaSession(new Uint8Array([1, 2, 3, 4]));

  // Input validation must throw RangeError before calling _malloc
  mallocCalls = 0;
  assert.throws(() => sess.masterAudio([0.1, 0.2]), RangeError);
  assert.throws(() => sess.masterAudio(new Float32Array(16), { sampleRate: 0 }), RangeError);
  assert.throws(() => sess.masterAudio(new Float32Array(16), { sampleRate: 24000.5 }), RangeError);
  assert.throws(() => sess.masterAudio(new Float32Array(16), { hisses: new Int32Array([0, 10, 20]) }), RangeError);
  assert.throws(() => sess.masterAudio(new Float32Array(16), { hisses: [[0, NaN]] }), RangeError);
  assert.throws(() => sess.masterAudio(new Float32Array(16), { hisses: "bad" }), RangeError);
  assert.equal(mallocCalls, 0, "_malloc must not be called on invalid masterAudio inputs");

  // Empty buffer returns cleanly without _malloc
  const empty = new Float32Array(0);
  assert.equal(sess.masterAudio(empty, { sampleRate: 24000, level: true }), empty);
  assert.equal(mallocCalls, 0, "_malloc must not be called for empty wav");

  // OOM on second allocation frees first allocation and never corrupts heap address 0
  mallocCalls = 0;
  freed.length = 0;
  failFrom = 2;
  assert.throws(() => sess.masterAudio(new Float32Array(16), { sampleRate: 24000, hisses: [[0, 8]] }), /out of memory/i);
  assert.equal(heap32[0], 0x12345678, "Heap address 0 must not be corrupted on masterAudio OOM");
  assert.equal(freed.length, 1, "First allocation must be freed when second _malloc returns 0");

  // Disposed session rejects masterAudio
  sess.dispose();
  assert.throws(() => sess.masterAudio(new Float32Array(16)), /disposed/i);

  // Backward compatibility: older 10-arg WASM build without do_deess parameter
  let legacyArgCount = -1, legacyPtr = 1024;
  const legacySb = makeSandbox({
    SakhiyaLayaWasm: async () => ({
      HEAPU8: heapU8,
      HEAP32: heap32,
      HEAPF32: heapF32,
      _malloc: (sz) => { const p = legacyPtr; legacyPtr += ((sz + 7) & ~7); return p; },
      _free: () => {},
      _sl_create_from_buffer: () => 1,
      _sl_destroy: () => {},
      _sl_get_sample_rate: () => 24000,
      _sl_get_channels: () => 64,
      _sl_master_audio: function (a, b, c, d, e, f, g, h, i, j) { legacyArgCount = arguments.length; return 0; },
    }),
  });
  const legacySess = await legacySb.SakhiyaGGUF.createLayaSession(new Uint8Array([1, 2, 3, 4]));
  legacySess.masterAudio(new Float32Array(8), { sampleRate: 24000, deess: true, level: true });
  assert.equal(legacyArgCount, 10, "Older 10-arg WASM _sl_master_audio must be called with 10 args");
  legacySess.dispose();
}

async function testMasterAudioParityAndRtfGate() {
  const factory = createWasmFactory();
  const sb = makeSandbox({ SakhiyaLayaWasm: () => factory({ wasmBinary: WASM_BIN }), Float64Array, Uint32Array });
  vm.runInContext(TTS_SRC, sb, { filename: "tts.js" });
  const refTts = new sb.SakhiyaWeb();
  const mod = await sb.SakhiyaGGUF.getLayaModule();
  assert.equal(typeof mod._sl_master_audio, "function", "WASM module must export _sl_master_audio");

  for (const tier of TIERS) {
    const sess = await sb.SakhiyaGGUF.createLayaSession(GGUF_BYTES[tier]);
    const isEn = CONFIGS[tier].lang === "en";
    const wantClear = CONFIGS[tier].clear_speech === true;
    const toks = isEn ? EN_TOKENS : NE_TOKENS;
    const out = sess.synthesizeChunk({ tokens: toks, seed: 42 });
    const sr = sess.getSampleRate();
    const hopLen = out.wav.length / out.hiss.length;
    const hisses = [];
    for (let t = 0; t < out.hiss.length; t++) {
      if (out.hiss[t]) hisses.push([Math.round(t * hopLen), Math.round((t + 1) * hopLen)]);
    }

    for (const isLong of [false, true]) {
      const wasmWav = out.wav.slice();
      sess.masterAudio(wasmWav, {
        sampleRate: sr,
        hisses,
        level: !isEn,
        cleanFloor: !isEn,
        deess: true,
        roomTone: isLong,
        isLong,
        clearSpeech: wantClear,
      });

      const jsWav = out.wav.slice();
      if (!isEn) {
        refTts._levelSpeech(jsWav, sr, hisses);
        refTts._cleanFloor(jsWav, sr, -52, 2.0);
      }
      refTts._deess(jsWav, sr);
      if (isLong && jsWav.length > 0) {
        const rt = refTts._roomNoise(jsWav.length, 11, 0.06), ra = Math.pow(10, -62 / 20);
        for (let i = 0; i < jsWav.length; i++) jsWav[i] += rt[i] * ra;
      }
      let peak = 1e-6;
      for (let i = 0; i < jsWav.length; i++) { const a = Math.abs(jsWav[i]); if (a > peak) peak = a; }
      const sc = (isLong ? 0.89 : 0.90) / peak;
      for (let i = 0; i < jsWav.length; i++) jsWav[i] = Math.max(-1, Math.min(1, jsWav[i] * sc));
      if (wantClear) refTts.clearSpeech(jsWav, sr);

      for (let i = 0; i < wasmWav.length; i++) {
        assert.ok(Number.isFinite(wasmWav[i]) && wasmWav[i] >= -1 && wasmWav[i] <= 1, `${tier}: sample ${i} out of bounds`);
      }
      const cos = cosineSimilarity(wasmWav, jsWav);
      assert.ok(cos >= 0.999, `${tier} (isLong=${isLong}): WASM mastering cosine ${cos.toFixed(6)} < 0.999`);
    }
    sess.dispose();
  }

  // 1-thread CPU mastering RTF regression gate (must stay well below 0.015x vs 0.120x pure-JS baseline)
  const sessLaya = await sb.SakhiyaGGUF.createLayaSession(GGUF_BYTES["sakhiya-laya"]);
  const baseWav = sessLaya.synthesizeChunk({ tokens: NE_TOKENS, seed: 42 }).wav;
  // Tile to ~5s of audio so timer granularity is negligible
  const sr = 24000;
  const tiled = new Float32Array(sr * 5);
  for (let off = 0; off < tiled.length; off += baseWav.length) {
    tiled.set(baseWav.subarray(0, Math.min(baseWav.length, tiled.length - off)), off);
  }
  const benchHisses = [[2400, 3600], [24000, 26000], [72000, 74000]];
  // Warmup
  sessLaya.masterAudio(tiled.slice(), { sampleRate: sr, hisses: benchHisses, level: true, cleanFloor: true, deess: true, roomTone: true, isLong: true, clearSpeech: true });
  const runs = 4;
  let elapsedMs = 0;
  for (let r = 0; r < runs; r++) {
    const buf = tiled.slice();
    const t0 = nodePerf.now();
    sessLaya.masterAudio(buf, { sampleRate: sr, hisses: benchHisses, level: true, cleanFloor: true, deess: true, roomTone: true, isLong: true, clearSpeech: true });
    elapsedMs += nodePerf.now() - t0;
  }
  const masterRtf = (elapsedMs / 1000) / (5 * runs);
  assert.ok(masterRtf < 0.015, `1-thread WASM mastering RTF ${masterRtf.toFixed(4)}x exceeded 0.015x gate`);
  sessLaya.dispose();
}

async function testWasmMasteringRoutingAndWorker() {
  const cfg = JSON.parse(fs.readFileSync(path.join(DOCS, "models", "nano", "config.json"), "utf-8"));
  const gguf = GGUF_BYTES["nano"];
  const factory = createWasmFactory();

  // 1. Verify _sayLaya uses WASM masterAudio and NEVER falls back to JS _levelSpeech/_cleanFloor/_roomNoise
  let isLetterFlag = false;
  const masterCalls = [];
  const sb = makeSandbox({
    SakhiyaLayaWasm: () => factory({ wasmBinary: WASM_BIN }),
    Float64Array,
    Uint32Array,
    SK: {
      normalizeAsync: async (t) => t,
      isLetter: () => isLetterFlag,
      vocaSymbols: () => ({ sym: ["<s>", "n", "ʌ", "m", "ʌ", "s", "t̪", "e", "</s>"], stress: [0, 0, 1, 0, 0, 0, 0, 1, 0] }),
      vocaSymbolsEn: () => ({ sym: ["<s>", "h", "ə", "l", "oʊ", "</s>"], stress: [0, 0, 0, 0, 1, 0], words: ["hello"] }),
    },
    MC: { registerModel() {}, async get() { return gguf.buffer.slice(gguf.byteOffset, gguf.byteOffset + gguf.byteLength); } },
    fetch: async (url) => {
      if (String(url).includes("config.json")) return { ok: true, json: async () => structuredClone(cfg) };
      return { ok: true, arrayBuffer: async () => gguf.buffer.slice(gguf.byteOffset, gguf.byteOffset + gguf.byteLength) };
    },
    URL,
  });
  vm.runInContext(TTS_SRC, sb, { filename: "tts.js" });
  const eng = new sb.SakhiyaWeb();
  await eng.init("tiny", "https://example.org/models/nano/");

  // Poison JS mastering methods to fail if _sayLaya ever reverts to pure-JS mastering on GGUF WASM
  eng._levelSpeech = () => { throw new Error("JS _levelSpeech must NOT be called on GGUF Laya WASM session"); };
  eng._cleanFloor = () => { throw new Error("JS _cleanFloor must NOT be called on GGUF Laya WASM session"); };
  eng._deess = () => { throw new Error("JS _deess must NOT be called on GGUF Laya WASM session"); };
  eng._roomNoise = () => { throw new Error("JS _roomNoise must NOT be called on GGUF Laya WASM session"); };

  const origMaster = eng.sess.laya_gguf.masterAudio.bind(eng.sess.laya_gguf);
  eng.sess.laya_gguf.masterAudio = (wav, opts) => {
    masterCalls.push({ ...opts });
    return origMaster(wav, opts);
  };

  // Shipped nano config has clear_speech: false -> must NOT apply clearSpeech even if opt.clear_speech is true
  const rShipped = await eng.say("नमस्ते", { lang: "ne", clear_speech: true });
  assert.equal(masterCalls.length, 1);
  assert.equal(masterCalls[0].level, true);
  assert.equal(masterCalls[0].cleanFloor, true);
  assert.equal(masterCalls[0].deess, true);
  assert.equal(masterCalls[0].clearSpeech, false);
  assert.equal(rShipped.clear_speech_applied, false);

  // Omitting clear_speech in a Laya config must default clearSpeech to false
  delete eng.cfg.clear_speech;
  const rOmitted = await eng.say("नमस्ते", { lang: "ne", clear_speech: true });
  assert.equal(masterCalls.length, 2);
  assert.equal(masterCalls[1].clearSpeech, false);
  assert.equal(rOmitted.clear_speech_applied, false);

  // Explicitly setting clear_speech: true in a Laya config must enable clearSpeech
  eng.cfg.clear_speech = true;
  const rExplicit = await eng.say("नमस्ते", { lang: "ne", clear_speech: true });
  assert.equal(masterCalls.length, 3);
  assert.equal(masterCalls[2].clearSpeech, true);
  assert.equal(rExplicit.clear_speech_applied, true);

  // eval_clean: true must bypass masterAudio completely even when cfg.clear_speech === true
  const rClean = await eng.say("नमस्ते", { lang: "ne", eval_clean: true, clear_speech: true });
  assert.equal(masterCalls.length, 3, "eval_clean: true must not call masterAudio");
  assert.equal(rClean.clear_speech_applied, false);

  // Isolated single letter (SK.isLetter === true) must skip clearSpeech even when cfg.clear_speech === true
  isLetterFlag = true;
  const rLetter = await eng.say("क", { lang: "ne", clear_speech: true });
  assert.equal(masterCalls.length, 4);
  assert.equal(masterCalls[3].clearSpeech, false);
  assert.equal(rLetter.clear_speech_applied, false);
  isLetterFlag = false;

  await eng.disposeSessions();

  // English Laya must skip _levelSpeech and _cleanFloor (level: false, cleanFloor: false),
  // and default clearSpeech to false unless cfg.clear_speech === true
  const cfgEn = JSON.parse(fs.readFileSync(path.join(DOCS, "models", "sakhiya-laya-en", "config.json"), "utf-8"));
  const ggufEn = GGUF_BYTES["sakhiya-laya-en"];
  const enCalls = [];
  const sbEn = makeSandbox({
    SakhiyaLayaWasm: () => factory({ wasmBinary: WASM_BIN }),
    Float64Array,
    Uint32Array,
    SK: {
      normalizeAsync: async (t) => t,
      vocaSymbolsEn: () => ({ sym: ["<s>", "h", "ə", "l", "oʊ", "</s>"], stress: [0, 0, 0, 0, 1, 0], words: ["hello"] }),
    },
    MC: { registerModel() {}, async get() { return ggufEn.buffer.slice(ggufEn.byteOffset, ggufEn.byteOffset + ggufEn.byteLength); } },
    fetch: async (url) => {
      if (String(url).includes("config.json")) return { ok: true, json: async () => structuredClone(cfgEn) };
      return { ok: true, arrayBuffer: async () => ggufEn.buffer.slice(ggufEn.byteOffset, ggufEn.byteOffset + ggufEn.byteLength) };
    },
    URL,
  });
  vm.runInContext(TTS_SRC, sbEn, { filename: "tts.js" });
  const engEn = new sbEn.SakhiyaWeb();
  await engEn.init("tiny", "https://example.org/models/sakhiya-laya-en/");
  const origEnMaster = engEn.sess.laya_gguf.masterAudio.bind(engEn.sess.laya_gguf);
  engEn.sess.laya_gguf.masterAudio = (wav, opts) => { enCalls.push({ ...opts }); return origEnMaster(wav, opts); };
  await engEn.say("hello", { lang: "en", clear_speech: true });
  assert.equal(enCalls.length, 1);
  assert.equal(enCalls[0].level, false, "English Laya must skip _levelSpeech");
  assert.equal(enCalls[0].cleanFloor, false, "English Laya must skip _cleanFloor");
  assert.equal(enCalls[0].deess, true, "English Laya must apply _deess");
  assert.equal(enCalls[0].clearSpeech, false, "Shipped English Laya must not stack clearSpeech on _deess");
  engEn.cfg.clear_speech = true;
  await engEn.say("hello", { lang: "en", clear_speech: true });
  assert.equal(enCalls.length, 2);
  assert.equal(enCalls[1].clearSpeech, true, "English Laya with explicit clear_speech: true must run clearSpeech");
  await engEn.disposeSessions();

  // 2. Verify sakhiya-worker.js preserves legacy non-Laya clear_speech default and defaults Laya to false
  let jsClearCalls = 0;
  let mockApplied = true;
  let mockCfg = { sample_rate: 24000, default_speed: 1.0, model_rev: "r1" };
  let mockIsLaya = false;
  let lastSayOpts = null;
  const posted = [];
  const workerEnv = vm.createContext({
    console, URL, Promise, Map, Set, Float32Array, Uint8Array, performance: nodePerf,
    postMessage(msg) { posted.push(msg); },
    importScripts() {
      workerEnv.SK = { load: () => Promise.resolve(), expand: t => t, normalizeAsync: async t => t, isLetter: () => false };
      workerEnv.STYLES = { neutral: { pause_scale: 1, pitch_scale: 1, pitch_shift: 0, energy_scale: 1 } };
      workerEnv.MC = { registerModel() {} };
      workerEnv.SakhiyaWeb = class {
        constructor() { this.sess = {}; this.cfg = null; this.laya = mockIsLaya; this.loadMs = 1; }
        async init() { this.laya = mockIsLaya; }
        clearSpeech(wav) { jsClearCalls++; return wav; }
        async say(text, opts) {
          lastSayOpts = { ...opts };
          return { wav: Float32Array.of(0.1, 0.2), sr: 24000, norm: text, phones: "p", clear_speech_applied: mockApplied && !!opts.clear_speech };
        }
      };
    },
    fetch: async () => ({ ok: true, async json() { return structuredClone(mockCfg); } }),
  });
  workerEnv.self = workerEnv;
  vm.runInContext(WORKER_SRC, workerEnv, { filename: "sakhiya-worker.js" });
  workerEnv.onmessage({ data: { type: "init", id: 1, base: "https://example.org/", ort: "https://ort.test/", v: "110", modelUrl: "https://example.org/models/sakhiya-2/" } });
  workerEnv.onmessage({ data: { type: "speak", id: 2, text: "नमस्ते।", opts: {}, group: 1 } });
  await new Promise(r => setTimeout(r, 20));
  assert.equal(lastSayOpts.clear_speech, true, "Legacy non-Laya worker must keep default clear_speech: true");
  assert.equal(jsClearCalls, 0, "Worker must NOT call JS clearSpeech when engine already applied it");
  mockApplied = false;
  workerEnv.onmessage({ data: { type: "speak", id: 3, text: "नमस्ते।", opts: {}, group: 2 } });
  await new Promise(r => setTimeout(r, 20));
  assert.equal(jsClearCalls, 1, "Legacy non-Laya worker must fall back to JS clearSpeech when clear_speech_applied is false");

  // Laya voice omitting clear_speech in config must default wantClear to false in worker
  jsClearCalls = 0;
  mockIsLaya = true;
  mockCfg = { sample_rate: 24000, default_speed: 1.0, model_rev: "r2", laya_sf: true };
  workerEnv.onmessage({ data: { type: "switchModel", id: 4, base: "https://example.org/", ort: "https://ort.test/", v: "110", modelUrl: "https://example.org/models/sakhiya-laya/" } });
  workerEnv.onmessage({ data: { type: "speak", id: 5, text: "नमस्ते।", opts: {}, group: 3 } });
  await new Promise(r => setTimeout(r, 20));
  assert.equal(lastSayOpts.clear_speech, undefined, "Laya worker omitting clear_speech must not request clear_speech");
  assert.equal(jsClearCalls, 0, "Laya worker omitting clear_speech must not apply post-hoc clearSpeech");

  // Laya voice with explicit clear_speech: true must enable wantClear in worker
  mockCfg = { sample_rate: 24000, default_speed: 1.0, model_rev: "r3", laya_sf: true, clear_speech: true };
  workerEnv.onmessage({ data: { type: "switchModel", id: 6, base: "https://example.org/", ort: "https://ort.test/", v: "110", modelUrl: "https://example.org/models/sakhiya-laya/" } });
  workerEnv.onmessage({ data: { type: "speak", id: 7, text: "नमस्ते।", opts: {}, group: 4 } });
  await new Promise(r => setTimeout(r, 20));
  assert.equal(lastSayOpts.clear_speech, true, "Laya worker with explicit clear_speech: true must pass clear_speech");
  assert.equal(jsClearCalls, 1, "Laya worker with explicit clear_speech: true falls back if clear_speech_applied is false");
}

async function testWasmBinaryMetadataAndDeessGate() {
  const wasmDir = path.join(DOCS, "wasm");
  const wasmFiles = fs.readdirSync(wasmDir).filter((f) => /^sakhiya_laya_wasm.*\.wasm$/.test(f)).sort();
  const expectedVariants = [
    "sakhiya_laya_wasm.wasm",
    "sakhiya_laya_wasm_mt.wasm",
    "sakhiya_laya_wasm_mt_relaxed.wasm",
    "sakhiya_laya_wasm_relaxed.wasm",
  ];
  for (const name of expectedVariants) {
    assert.ok(wasmFiles.includes(name), `Missing expected Laya WASM binary: ${name}`);
  }
  const needle = Buffer.from("laya.final_chha", "utf-8");
  for (const name of wasmFiles) {
    const bin = fs.readFileSync(path.join(wasmDir, name));
    assert.ok(bin.includes(needle), `${name} is missing GGUF metadata string "laya.final_chha" (stale WASM build)`);
  }

  // Benchmark _sl_master_audio(..., do_deess=1) on 10 s of 24 kHz audio (1 ms decimation baseline ~9 ms vs ~26.5 ms regression).
  const sr = 24000;
  const nSamples = sr * 10;
  const plainFactory = createWasmFactory();
  const sbBase = makeSandbox({ SakhiyaLayaWasm: () => plainFactory({ wasmBinary: WASM_BIN }) });
  const baseSess = await sbBase.SakhiyaGGUF.createLayaSession(GGUF_BYTES["sakhiya-laya"]);
  const chunk = baseSess.synthesizeChunk({ tokens: NE_TOKENS, seed: 42 }).wav;
  baseSess.dispose();
  const audio10s = new Float32Array(nSamples);
  for (let off = 0; off < nSamples; off += chunk.length) {
    audio10s.set(chunk.subarray(0, Math.min(chunk.length, nSamples - off)), off);
  }

  const variants = [{ name: "sakhiya_laya_wasm", factory: plainFactory, bin: WASM_BIN }];
  if (makeSandbox({ WebAssembly }).SakhiyaGGUF.hasRelaxedSimd()) {
    const relaxedSrc = fs.readFileSync(path.join(wasmDir, "sakhiya_laya_wasm_relaxed.js"), "utf-8");
    const relaxedBin = fs.readFileSync(path.join(wasmDir, "sakhiya_laya_wasm_relaxed.wasm"));
    const relaxedFactory = new Function("require", "__dirname", "__filename", relaxedSrc + "\nreturn SakhiyaLayaWasm;")(
      require, wasmDir, path.join(wasmDir, "sakhiya_laya_wasm_relaxed.js")
    );
    variants.push({ name: "sakhiya_laya_wasm_relaxed", factory: relaxedFactory, bin: relaxedBin });
  }

  for (const { name, factory, bin } of variants) {
    const mod = await factory({ wasmBinary: bin });
    const ptr = mod._malloc(nSamples * 4);
    assert.ok(ptr !== 0, `${name}: _malloc failed for 10 s de-esser benchmark`);
    try {
      for (let w = 0; w < 2; w++) {
        mod.HEAPF32.set(audio10s, ptr >> 2);
        const rc = mod._sl_master_audio(ptr, nSamples, sr, 0, 0, 0, 0, 0, 0, 0, 1);
        assert.equal(rc, 0, `${name}: warmup _sl_master_audio failed`);
      }
      const times = [];
      for (let r = 0; r < 7; r++) {
        mod.HEAPF32.set(audio10s, ptr >> 2);
        const t0 = nodePerf.now();
        const rc = mod._sl_master_audio(ptr, nSamples, sr, 0, 0, 0, 0, 0, 0, 0, 1);
        const dt = nodePerf.now() - t0;
        assert.equal(rc, 0, `${name}: _sl_master_audio failed`);
        times.push(dt);
      }
      times.sort((a, b) => a - b);
      const medianMs = times[Math.floor(times.length / 2)];
      assert.ok(
        medianMs < 15,
        `${name}: 10 s 24 kHz _sl_master_audio(..., do_deess=1) median ${medianMs.toFixed(2)} ms exceeded 15 ms budget`
      );
    } finally {
      mod._free(ptr);
    }
  }
}

async function testMtWasmFallbackAndOrtWorkerThreads() {
  const makeMockMtModule = () => {
    let threads = 1;
    return {
      HEAPU8: new Uint8Array(64),
      _malloc: () => 8,
      _free: () => {},
      _sl_create_from_buffer: () => 1,
      _sl_destroy: () => {},
      _sl_set_threads: (_h, n) => { threads = n; },
      _sl_get_threads: () => threads,
    };
  };

  // 1a. Isolated worker with relaxed SIMD prefers sakhiya_laya_wasm_mt_relaxed and passes mainScriptUrlOrBlob
  const loadedMtRelaxed = [];
  const mtRelaxedOpts = [];
  const sbMtRelaxed = makeSandbox({
    crossOriginIsolated: true,
    SharedArrayBuffer,
    Atomics,
    WebAssembly: { validate: () => true },
    location: { href: "https://example.org/sakhiya-worker.js" },
    URL,
    navigator: { hardwareConcurrency: 8 },
    importScripts(u) {
      loadedMtRelaxed.push(String(u));
      sbMtRelaxed.SakhiyaLayaWasm = async (opts) => {
        mtRelaxedOpts.push(opts);
        return makeMockMtModule();
      };
    },
  });
  const sessMtRelaxed = await sbMtRelaxed.SakhiyaGGUF.createLayaSession(new Uint8Array([1, 2, 3, 4]), "https://example.org/wasm/");
  assert.deepEqual(loadedMtRelaxed, ["https://example.org/wasm/sakhiya_laya_wasm_mt_relaxed.js"]);
  assert.equal(mtRelaxedOpts[0].mainScriptUrlOrBlob, "https://example.org/wasm/sakhiya_laya_wasm_mt_relaxed.js");
  assert.equal(sessMtRelaxed.getThreads(), 4, "MT relaxed session must configure bounded worker thread count");
  sessMtRelaxed.dispose();

  // 1b. Isolated worker with relaxed SIMD falls back to sakhiya_laya_wasm_mt when _mt_relaxed fails
  const loadedMtRelaxedFallback = [];
  const mtFallbackOpts = [];
  const sbMtRelaxedFb = makeSandbox({
    crossOriginIsolated: true,
    SharedArrayBuffer,
    Atomics,
    WebAssembly: { validate: () => true },
    location: { href: "https://example.org/sakhiya-worker.js" },
    URL,
    console: { ...console, warn() {} },
    navigator: { hardwareConcurrency: 8 },
    importScripts(u) {
      loadedMtRelaxedFallback.push(String(u));
      if (String(u).includes("sakhiya_laya_wasm_mt_relaxed.js")) {
        throw new Error("Simulated MT relaxed 404");
      }
      sbMtRelaxedFb.SakhiyaLayaWasm = async (opts) => {
        mtFallbackOpts.push(opts);
        return makeMockMtModule();
      };
    },
  });
  const sessMtFb = await sbMtRelaxedFb.SakhiyaGGUF.createLayaSession(new Uint8Array([1, 2, 3, 4]), "https://example.org/wasm/");
  assert.deepEqual(loadedMtRelaxedFallback, [
    "https://example.org/wasm/sakhiya_laya_wasm_mt_relaxed.js",
    "https://example.org/wasm/sakhiya_laya_wasm_mt.js",
  ]);
  assert.equal(mtFallbackOpts[0].mainScriptUrlOrBlob, "https://example.org/wasm/sakhiya_laya_wasm_mt.js");
  assert.equal(sessMtFb.getThreads(), 4, "Plain MT fallback must retain MT thread count");
  sessMtFb.dispose();

  // 1c. Isolated worker with relaxed SIMD falls back to ST when both MT variants fail
  const loadedMt = [];
  const sbMt = makeSandbox({
    crossOriginIsolated: true,
    SharedArrayBuffer,
    Atomics,
    WebAssembly: { validate: () => true },
    console: { ...console, warn() {} },
    navigator: { hardwareConcurrency: 8 },
    importScripts(u) {
      loadedMt.push(String(u));
      if (String(u).includes("sakhiya_laya_wasm_mt")) {
        throw new Error("Simulated MT 404");
      }
      sbMt.SakhiyaLayaWasm = () => createWasmFactory()({ wasmBinary: WASM_BIN });
    },
  });
  const sessFallback = await sbMt.SakhiyaGGUF.createLayaSession(GGUF_BYTES["sakhiya-laya"], "https://example.org/wasm/");
  assert.deepEqual(loadedMt, [
    "https://example.org/wasm/sakhiya_laya_wasm_mt_relaxed.js",
    "https://example.org/wasm/sakhiya_laya_wasm_mt.js",
    "https://example.org/wasm/sakhiya_laya_wasm_relaxed.js",
  ]);
  assert.equal(sessFallback.getThreads(), 1, "ST fallback must report 1 thread");
  sessFallback.dispose();

  // 1d. Isolated worker WITHOUT relaxed SIMD skips _mt_relaxed and loads plain _mt (falling back to plain ST if _mt fails)
  const loadedMtNoRelaxed = [];
  const sbMtNoRelaxed = makeSandbox({
    crossOriginIsolated: true,
    SharedArrayBuffer,
    Atomics,
    WebAssembly: { validate: () => false },
    console: { ...console, warn() {} },
    navigator: { hardwareConcurrency: 8 },
    importScripts(u) {
      loadedMtNoRelaxed.push(String(u));
      if (String(u).includes("sakhiya_laya_wasm_mt.js")) {
        throw new Error("Simulated MT 404");
      }
      sbMtNoRelaxed.SakhiyaLayaWasm = () => createWasmFactory()({ wasmBinary: WASM_BIN });
    },
  });
  const sessNoRelaxed = await sbMtNoRelaxed.SakhiyaGGUF.createLayaSession(GGUF_BYTES["sakhiya-laya"], "https://example.org/wasm/");
  assert.deepEqual(loadedMtNoRelaxed, [
    "https://example.org/wasm/sakhiya_laya_wasm_mt.js",
    "https://example.org/wasm/sakhiya_laya_wasm.js",
  ]);
  assert.equal(sessNoRelaxed.getThreads(), 1, "Plain ST fallback must report 1 thread");
  sessNoRelaxed.dispose();

  // 2. Non-isolated worker skips MT WASM entirely
  const loadedSt = [];
  const sbSt = makeSandbox({
    crossOriginIsolated: false,
    SharedArrayBuffer,
    Atomics,
    WebAssembly: { validate: () => true },
    navigator: { hardwareConcurrency: 8 },
    importScripts(u) {
      loadedSt.push(String(u));
      sbSt.SakhiyaLayaWasm = () => createWasmFactory()({ wasmBinary: WASM_BIN });
    },
  });
  const sessSt = await sbSt.SakhiyaGGUF.createLayaSession(GGUF_BYTES["sakhiya-laya"], "https://example.org/wasm/");
  assert.ok(!loadedSt.some((u) => u.includes("sakhiya_laya_wasm_mt")), "Non-isolated worker must not request MT WASM");
  sessSt.dispose();

  // 3. Web Worker ORT numThreads uses Math.min(4, hardwareConcurrency) when isolated, 1 otherwise
  for (const [isolated, hc, expectedThreads] of [[true, 8, 4], [true, 2, 2], [false, 8, 1]]) {
    const mockOrt = { env: { wasm: { numThreads: 0, wasmPaths: "" } } };
    const sbOrt = makeSandbox({
      crossOriginIsolated: isolated,
      SharedArrayBuffer: isolated ? SharedArrayBuffer : undefined,
      navigator: { hardwareConcurrency: hc },
      importScripts() {},
      ort: mockOrt,
    });
    vm.runInContext(TTS_SRC, sbOrt, { filename: "tts.js" });
    const eng = new sbOrt.SakhiyaWeb();
    await eng._ensureOrt();
    assert.equal(
      mockOrt.env.wasm.numThreads,
      expectedThreads,
      `Worker ORT numThreads mismatch for isolated=${isolated}, hc=${hc}`
    );
  }
}

async function testVoiceSwitchAndMtPoolRegression() {
  // 1. createLayaSession() destroys the native handle if post-create thread setup throws
  {
    const destroyed = [];
    const mockMod = {
      HEAPU8: new Uint8Array(64),
      _malloc: () => 8,
      _free: () => {},
      _sl_create_from_buffer: () => 77,
      _sl_set_threads: () => { throw new Error("pthread setup failed"); },
      _sl_destroy: (h) => { destroyed.push(h); },
    };
    const sb = makeSandbox({ SakhiyaLayaWasm: async () => mockMod });
    await assert.rejects(
      () => sb.SakhiyaGGUF.createLayaSession(new Uint8Array([1, 2, 3, 4])),
      /pthread setup failed/
    );
    assert.deepEqual(destroyed, [77], "createLayaSession must call _sl_destroy(handle) if _sl_set_threads throws");
  }

  // 2. disposeSessions() deduplicates shared handles and skips null entries
  {
    const sb = makeSandbox();
    vm.runInContext(TTS_SRC, sb, { filename: "tts.js" });
    const eng = new sb.SakhiyaWeb();
    let disposeCount = 0;
    const shared = { _isGGUF: true, dispose() { disposeCount++; } };
    eng.sess = { laya_gguf: shared, alias: shared, sanskrit: null };
    await eng.disposeSessions();
    assert.equal(disposeCount, 1, "Shared session handles must be disposed exactly once");
    assert.deepEqual(Object.keys(eng.sess), [], "disposeSessions must clear this.sess");
  }

  // 3. sakhiya-worker.js fallback loop awaits _isGGUF dispose() before loadModel(m) when disposeSessions is absent
  {
    const events = [];
    const posted = [];
    let pendingWaiter = null;
    const waitMsg = (id) => new Promise((resolve) => { pendingWaiter = { id, resolve }; });
    const workerEnv = vm.createContext({
      console, URL, Promise, Map, Set, Float32Array, Uint8Array, performance: nodePerf,
      setTimeout, clearTimeout,
      postMessage(msg) {
        posted.push(msg);
        if (pendingWaiter && msg.id === pendingWaiter.id && (msg.type === "ready" || msg.type === "error")) {
          const r = pendingWaiter.resolve;
          pendingWaiter = null;
          r(msg);
        }
      },
      importScripts() {
        workerEnv.SK = { load: () => Promise.resolve(), expand: t => t, normalizeAsync: async t => t, isLetter: () => false };
        workerEnv.STYLES = { neutral: { pause_scale: 1, pitch_scale: 1, pitch_shift: 0, energy_scale: 1 } };
        workerEnv.MC = { registerModel() {} };
        workerEnv.SakhiyaWeb = class {
          constructor() { this.sess = {}; this.cfg = null; this.loadMs = 1; }
          async init(_variant, base) {
            events.push(`init:${base}`);
            this.sess.laya_gguf = {
              _isGGUF: true,
              async dispose() {
                events.push(`dispose:start:${base}`);
                await new Promise(r => setTimeout(r, 15));
                events.push(`dispose:done:${base}`);
              },
            };
          }
        };
      },
      fetch: async () => ({ ok: true, async json() { return { sample_rate: 24000, default_speed: 1.0, model_rev: "r1" }; } }),
    });
    workerEnv.self = workerEnv;
    workerEnv.window = workerEnv;
    vm.runInContext(WORKER_SRC, workerEnv, { filename: "sakhiya-worker.js" });

    let p = waitMsg(1);
    workerEnv.onmessage({ data: { type: "init", id: 1, base: "https://example.org/", ort: "https://ort.test/", v: "110", modelUrl: "https://example.org/models/v1/" } });
    assert.equal((await p).type, "ready");

    p = waitMsg(2);
    workerEnv.onmessage({ data: { type: "switchModel", id: 2, modelUrl: "https://example.org/models/v2/" } });
    assert.equal((await p).type, "ready");
    assert.deepEqual(
      events,
      [
        "init:https://example.org/models/v1/",
        "dispose:start:https://example.org/models/v1/",
        "dispose:done:https://example.org/models/v1/",
        "init:https://example.org/models/v2/",
      ],
      "switchModel fallback must await _isGGUF dispose() before starting next loadModel()"
    );
  }

  // 4. Repeated switchModel() across real Laya voices on real sakhiya_laya_wasm_mt.wasm:
  //    asserts 0 leaked handles, flat WASM heap, and 0 worker spawns above 4.
  const workerThreads = require("node:worker_threads");
  const WASM_MT_JS_SRC = fs.readFileSync(path.join(DOCS, "wasm", "sakhiya_laya_wasm_mt.js"), "utf-8");
  const WASM_MT_BIN = fs.readFileSync(path.join(DOCS, "wasm", "sakhiya_laya_wasm_mt.wasm"));
  let workerSpawns = 0;
  const spawnedWorkers = [];
  class TrackedWorker extends workerThreads.Worker {
    constructor(...args) {
      super(...args);
      workerSpawns++;
      spawnedWorkers.push(this);
    }
  }
  const mtRequire = (id) => (id === "node:worker_threads" || id === "worker_threads")
    ? { ...workerThreads, Worker: TrackedWorker }
    : require(id);
  const mtFactory = new Function("require", "__dirname", "__filename", WASM_MT_JS_SRC + "\nreturn SakhiyaLayaWasm;")(
    mtRequire,
    path.join(DOCS, "wasm"),
    path.join(DOCS, "wasm", "sakhiya_laya_wasm_mt.js")
  );

  const activeHandles = new Set();
  let maxActiveHandles = 0;
  let createdHandles = 0;
  let destroyedHandles = 0;
  let mtMod = null;
  let mtModuleInstantiations = 0;
  let pendingWaiter = null;
  const waitMsg = (id) => new Promise((resolve) => { pendingWaiter = { id, resolve }; });

  const workerEnv = vm.createContext({
    console, URL, Promise, Map, Set, Array, Object, Number, String, Boolean, Math, JSON, Date,
    Uint8Array, Int32Array, Float32Array, Float64Array, Uint32Array, BigInt, BigInt64Array,
    RangeError, Error, encodeURIComponent, setTimeout, clearTimeout,
    performance: nodePerf,
    crossOriginIsolated: true,
    SharedArrayBuffer,
    Atomics,
    navigator: { hardwareConcurrency: 4 },
    location: new URL("https://example.org/"),
    postMessage(msg) {
      if (pendingWaiter && msg.id === pendingWaiter.id && (msg.type === "ready" || msg.type === "error")) {
        const r = pendingWaiter.resolve;
        pendingWaiter = null;
        r(msg);
      }
    },
    importScripts(...urls) {
      for (const raw of urls) {
        const u = String(raw);
        if (u.includes("gguf_session.js")) {
          vm.runInContext(GGUF_SESSION_SRC, workerEnv, { filename: "gguf_session.js" });
        } else if (u.includes("tts.js")) {
          workerEnv.SK = {
            load: () => Promise.resolve(),
            loadEnLexicon: () => Promise.resolve(),
            expand: t => t,
            normalizeAsync: async t => t,
            isLetter: () => false,
            vocaSymbols: () => ({ sym: ["<s>", "n", "ʌ", "m", "ʌ", "s", "t̪", "e", "</s>"], stress: [0, 0, 1, 0, 0, 0, 0, 1, 0] }),
            vocaSymbolsEn: () => ({ sym: ["<s>", "h", "ə", "l", "oʊ", "</s>"], stress: [0, 0, 0, 0, 1, 0], words: ["hello"] }),
          };
          workerEnv.STYLES = { neutral: { pause_scale: 1, pitch_scale: 1, pitch_shift: 0, energy_scale: 1 } };
          workerEnv.MC = {
            registerModel() {},
            async get(url) {
              const m = String(url).match(/\/models\/([^/]+)\//);
              const bytes = GGUF_BYTES[m[1]];
              return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
            },
          };
          vm.runInContext(TTS_SRC, workerEnv, { filename: "tts.js" });
        } else if (u.includes("sakhiya_laya_wasm_mt.js")) {
          workerEnv.SakhiyaLayaWasm = async () => {
            mtModuleInstantiations++;
            const mod = await mtFactory({ wasmBinary: WASM_MT_BIN });
            const origCreate = mod._sl_create_from_buffer.bind(mod);
            const origDestroy = mod._sl_destroy.bind(mod);
            mod._sl_create_from_buffer = (ptr, len) => {
              const h = origCreate(ptr, len);
              if (h) {
                createdHandles++;
                activeHandles.add(h);
                if (activeHandles.size > maxActiveHandles) maxActiveHandles = activeHandles.size;
              }
              return h;
            };
            mod._sl_destroy = (h) => {
              if (h) {
                destroyedHandles++;
                activeHandles.delete(h);
              }
              return origDestroy(h);
            };
            mtMod = mod;
            return mod;
          };
        }
      }
    },
    fetch: async (url) => {
      const s = String(url);
      const m = s.match(/\/models\/([^/]+)\//);
      assert.ok(m && CONFIGS[m[1]], `Unexpected fetch URL in MT switch test: ${s}`);
      if (s.includes("config.json")) {
        return { ok: true, async json() { return structuredClone(CONFIGS[m[1]]); } };
      }
      const bytes = GGUF_BYTES[m[1]];
      return { ok: true, async arrayBuffer() { return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength); } };
    },
  });
  workerEnv.self = workerEnv;
  workerEnv.window = workerEnv;
  vm.runInContext(WORKER_SRC, workerEnv, { filename: "sakhiya-worker.js" });

  try {
    const switchOrder = ["sakhiya-laya-en", "sakhiya-laya", "sakhiya-laya-bi", "sakhiya-laya-v2", "nano", "sakhiya-laya-en"];
    let reqId = 1;

    const initP = waitMsg(reqId);
    workerEnv.onmessage({
      data: {
        type: "init",
        id: reqId++,
        base: "https://example.org/",
        ort: "https://ort.test/",
        v: "110",
        modelUrl: `https://example.org/models/${switchOrder[0]}/`,
      },
    });
    const initRes = await initP;
    assert.equal(initRes.type, "ready", `MT init failed: ${initRes.message || ""}`);
    assert.equal(mtModuleInstantiations, 1, "MT WASM module must be instantiated once and cached");
    assert.ok(mtMod && mtMod._isMt, "Expected real MT WASM module to be active");
    assert.equal(activeHandles.size, 1, "Initial load must have exactly 1 active handle");
    assert.equal(workerSpawns, 4, `Expected 4 pre-allocated MT pool workers, got ${workerSpawns}`);
    const baselineHeapBytes = mtMod.HEAPU8.buffer.byteLength;

    for (let i = 1; i < switchOrder.length; i++) {
      const tier = switchOrder[i];
      const swP = waitMsg(reqId);
      workerEnv.onmessage({
        data: {
          type: "switchModel",
          id: reqId++,
          base: "https://example.org/",
          modelUrl: `https://example.org/models/${tier}/`,
        },
      });
      const swRes = await swP;
      assert.equal(swRes.type, "ready", `MT switchModel #${i} (${tier}) failed: ${swRes.message || ""}`);
      assert.equal(mtModuleInstantiations, 1, "MT WASM module must stay cached across switches");
      assert.equal(activeHandles.size, 1, `Switch #${i} (${tier}) leaked a handle: active=${activeHandles.size}`);
      assert.equal(maxActiveHandles, 1, `Switch #${i} (${tier}) overlapped handles before teardown: max=${maxActiveHandles}`);
      assert.equal(
        mtMod.HEAPU8.buffer.byteLength,
        baselineHeapBytes,
        `Switch #${i} (${tier}) grew MT WASM heap: ${mtMod.HEAPU8.buffer.byteLength} vs ${baselineHeapBytes}`
      );
      assert.equal(workerSpawns, 4, `Switch #${i} (${tier}) spawned workers above 4-worker pool: ${workerSpawns}`);
    }

    assert.equal(createdHandles, switchOrder.length, "Expected one created handle per voice load");
    assert.equal(destroyedHandles, switchOrder.length - 1, "Expected prior handle destroyed on every switch");

    // Dispose the final active handle cleanly and confirm 0 leaked handles
    for (const h of [...activeHandles]) mtMod._sl_destroy(h);
    assert.equal(activeHandles.size, 0, "Expected 0 active handles after final teardown");
    assert.equal(createdHandles, destroyedHandles, "Every created handle must be destroyed (0 leaks)");
    assert.equal(workerSpawns, 4, `Total MT worker spawns ${workerSpawns} must stay at 4`);
  } finally {
    await Promise.all(spawnedWorkers.map(w => w.terminate().catch(() => {})));
  }
}

// Radix-2 in-place FFT for 10-11.5 kHz vs 1-4 kHz spectral air metric (matching tts/sonnet/nepbench/acoustic.py).
function fftRadix2(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = -2 * Math.PI / len;
    const wLenRe = Math.cos(ang), wLenIm = Math.sin(ang);
    const half = len >> 1;
    for (let i = 0; i < n; i += len) {
      let wRe = 1, wIm = 0;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j], uIm = im[i + j];
        const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
        const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nRe = wRe * wLenRe - wIm * wLenIm;
        wIm = wRe * wLenIm + wIm * wLenRe;
        wRe = nRe;
      }
    }
  }
}

function computeAirDb(wav, sr) {
  const nfft = 1024;
  const hop = nfft >> 1;
  const win = new Float64Array(nfft);
  for (let i = 0; i < nfft; i++) win[i] = 0.5 * (1 - Math.cos(2 * Math.PI * i / nfft));
  const re = new Float64Array(nfft), im = new Float64Array(nfft);
  const psd = new Float64Array((nfft >> 1) + 1);
  let frames = 0;
  for (let off = 0; off + nfft <= wav.length; off += hop) {
    for (let i = 0; i < nfft; i++) { re[i] = wav[off + i] * win[i]; im[i] = 0; }
    fftRadix2(re, im);
    for (let k = 0; k <= (nfft >> 1); k++) psd[k] += re[k] * re[k] + im[k] * im[k];
    frames++;
  }
  assert.ok(frames > 0, "Waveform too short for spectral air measurement");
  let air = 0, mid = 0;
  for (let k = 0; k <= (nfft >> 1); k++) {
    const hz = (k * sr) / nfft;
    if (hz >= 10000 && hz <= 11500) air += psd[k];
    if (hz >= 1000 && hz <= 4000) mid += psd[k];
  }
  return 10 * Math.log10((air + 1e-30) / (mid + 1e-30));
}

async function testMasteredGgufVsOnnxParityGate() {
  const FRONTEND_JSON = JSON.parse(fs.readFileSync(path.join(DOCS, "data", "frontend.json"), "utf-8"));
  const EN_LEX = new Uint8Array(zlib.gunzipSync(fs.readFileSync(path.join(DOCS, "data", "en_lexicon.v2.bin.gz"))));
  const G2P_SRC = fs.readFileSync(path.join(DOCS, "g2p.js"), "utf-8");
  const VOCA_SRC = fs.readFileSync(path.join(DOCS, "voca_frontend.js"), "utf-8");
  const PROSODY_SRC = fs.readFileSync(path.join(DOCS, "prosody.js"), "utf-8");
  const ROMAN_SRC = fs.readFileSync(path.join(DOCS, "roman.js"), "utf-8");
  const LAYA_SF_SRC = fs.readFileSync(path.join(DOCS, "laya_sf.js"), "utf-8");

  class MockTensor {
    constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; }
  }

  const factory = createWasmFactory();
  const sb = makeSandbox({
    SakhiyaLayaWasm: () => factory({ wasmBinary: WASM_BIN }),
    Float64Array,
    Uint32Array,
    Int16Array,
    Uint16Array,
    DataView,
    ArrayBuffer,
    URL,
    ort: { Tensor: MockTensor, env: { wasm: {} } },
    fetch: async () => ({ ok: true, json: async () => FRONTEND_JSON }),
  });
  vm.runInContext(G2P_SRC, sb, { filename: "g2p.js" });
  vm.runInContext(VOCA_SRC, sb, { filename: "voca_frontend.js" });
  vm.runInContext(PROSODY_SRC, sb, { filename: "prosody.js" });
  vm.runInContext(ROMAN_SRC, sb, { filename: "roman.js" });
  vm.runInContext(LAYA_SF_SRC, sb, { filename: "laya_sf.js" });
  vm.runInContext(TTS_SRC, sb, { filename: "tts.js" });
  await sb.SK.load("data/frontend.json", FRONTEND_JSON);
  sb.SK.setEnLexicon(EN_LEX);

  async function runPair(tier, cfgOverride, text, lang, extraOpts = {}) {
    const cfg = Object.assign(structuredClone(CONFIGS[tier]), cfgOverride || {});
    if (cfgOverride && Object.prototype.hasOwnProperty.call(cfgOverride, "clear_speech") && cfgOverride.clear_speech === undefined) {
      delete cfg.clear_speech;
    }
    const ggufSess = await sb.SakhiyaGGUF.createLayaSession(GGUF_BYTES[tier]);
    try {
      const hasVoicedF = cfg.min_phase_folded === false;
      const engGguf = new sb.SakhiyaWeb();
      engGguf.cfg = structuredClone(cfg);
      engGguf.laya = true;
      engGguf.bi = cfg.lang === "ne-en";
      engGguf.symIdx = engGguf.bi ? new Map(cfg.symbols.map((p, i) => [p, i])) : null;
      engGguf.sess.laya_gguf = ggufSess;

      const engOnnx = new sb.SakhiyaWeb();
      engOnnx.cfg = structuredClone(cfg);
      engOnnx.laya = true;
      engOnnx.bi = cfg.lang === "ne-en";
      engOnnx.symIdx = engOnnx.bi ? new Map(cfg.symbols.map((p, i) => [p, i])) : null;
      engOnnx.sess.c_enc = {
        inputNames: ["tokens", "stress"],
        async run(feeds) {
          const ids = Int32Array.from(feeds.tokens.data, Number);
          const stress = Int32Array.from(feeds.stress.data, Number);
          const e = ggufSess.encode({ tokens: ids, stress });
          return {
            hidden: { data: e.hidden, dims: [1, ids.length, e.channels] },
            dur_log: { data: e.dur_log, dims: [1, ids.length] },
            pause_logit: { data: e.pause_logit, dims: [1, ids.length] },
          };
        },
      };
      engOnnx.sess.c_dec = {
        inputNames: ["expanded_hidden", "frame_feat", "vowel_mask", "pitch_range"],
        async run(feeds) {
          const T = feeds.vowel_mask.dims[1];
          const d = ggufSess.decode({
            expandedHidden: feeds.expanded_hidden.data,
            frameFeat: feeds.frame_feat.data,
            vowelMask: feeds.vowel_mask.data,
            pitchRange: feeds.pitch_range.data[0],
          });
          const out = {
            h_coeffs: { data: d.h_coeffs, dims: [1, T, d.hw] },
            n_coeffs: { data: d.n_coeffs, dims: [1, T, d.nw] },
            f0_hz: { data: d.f0_hz, dims: [1, T] },
          };
          if (hasVoicedF) out.voiced_f = { data: d.voiced_f, dims: [1, T] };
          return out;
        },
      };

      const rG = await engGguf.say(text, Object.assign({ lang }, extraOpts));
      const rO = await engOnnx.say(text, Object.assign({ lang }, extraOpts));
      const cos = cosineSimilarity(rG.wav, rO.wav);
      const airG = computeAirDb(rG.wav, rG.sr);
      const airO = computeAirDb(rO.wav, rO.sr);
      return { rG, rO, cos, airG, airO, airDiff: Math.abs(airG - airO) };
    } finally {
      ggufSess.dispose();
    }
  }

  let minCos = 1.0, maxAirDiff = 0.0;
  for (const tier of TIERS) {
    assert.equal(
      CONFIGS[tier].clear_speech,
      false,
      `${tier}: shipped Laya config.json must explicitly set "clear_speech": false`
    );
    const lang = CONFIGS[tier].lang || "ne";
    const prompts = lang === "en"
      ? [["Hello, welcome to Sakhiya.", "en"]]
      : lang === "ne-en"
        ? [["नमस्ते, नेपाल सुन्दर देश हो।", "ne-en"], ["आजको meeting तीन बजे start हुन्छ।", "ne-en"]]
        : [["नमस्ते, नेपाल सुन्दर देश हो।", "ne"]];

    for (const [text, pLang] of prompts) {
      const res = await runPair(tier, null, text, pLang);
      assert.equal(res.rG.clear_speech_applied, false, `${tier}: GGUF must not stack clearSpeech on _deess`);
      assert.equal(res.rO.clear_speech_applied, false, `${tier}: ONNX must not stack clearSpeech on _deess`);
      assert.ok(res.cos >= 0.9999, `${tier}: mastered GGUF-vs-ONNX cosine ${res.cos.toFixed(6)} < 0.9999`);
      assert.ok(res.airDiff <= 0.1, `${tier}: mastered spectral air diff ${res.airDiff.toFixed(4)} dB > 0.1 dB`);
      if (res.cos < minCos) minCos = res.cos;
      if (res.airDiff > maxAirDiff) maxAirDiff = res.airDiff;
    }
  }

  // Omitted clear_speech in a Laya test config must disable clearSpeech on both GGUF and ONNX with full parity
  for (const [tier, text, lang] of [["sakhiya-laya", "नमस्ते, नेपाल सुन्दर देश हो।", "ne"], ["sakhiya-laya-en", "Hello, welcome to Sakhiya.", "en"]]) {
    const omitRes = await runPair(tier, { clear_speech: undefined }, text, lang);
    assert.equal(omitRes.rG.clear_speech_applied, false, `${tier} (omitted): GGUF must default clear_speech to false`);
    assert.equal(omitRes.rO.clear_speech_applied, false, `${tier} (omitted): ONNX must default clear_speech to false`);
    assert.ok(omitRes.cos >= 0.9999, `${tier} (omitted): cosine ${omitRes.cos.toFixed(6)} < 0.9999`);
    assert.ok(omitRes.airDiff <= 0.1, `${tier} (omitted): spectral air diff ${omitRes.airDiff.toFixed(4)} dB > 0.1 dB`);

    // Explicit clear_speech: true must apply clearSpeech symmetrically on both GGUF+WASM and ONNX+JS
    const onRes = await runPair(tier, { clear_speech: true }, text, lang);
    assert.equal(onRes.rG.clear_speech_applied, true, `${tier} (explicit true): GGUF must apply clearSpeech`);
    assert.equal(onRes.rO.clear_speech_applied, true, `${tier} (explicit true): ONNX must apply clearSpeech`);
    assert.ok(onRes.cos >= 0.9999, `${tier} (explicit true): cosine ${onRes.cos.toFixed(6)} < 0.9999`);
    assert.ok(onRes.airDiff <= 0.1, `${tier} (explicit true): spectral air diff ${onRes.airDiff.toFixed(4)} dB > 0.1 dB`);
    assert.ok(
      cosineSimilarity(omitRes.rG.wav, onRes.rG.wav) < 0.995,
      `${tier}: explicit clear_speech: true must audibly differ from default disabled state`
    );
  }
  // Pitch shift parity gate on sakhiya-laya: neutral matches baseline, non-zero pitch_shift and expressive style
  // produce distinct, finite, shifted-F0 waveforms on both GGUF+WASM and ONNX+JS with close cross-backend parity.
  {
    const text = "नमस्ते, नेपाल सुन्दर देश हो।";
    const base = await runPair("sakhiya-laya", null, text, "ne", {});
    const zero = await runPair("sakhiya-laya", null, text, "ne", { pitch_shift: 0.0 });
    const expr = await runPair("sakhiya-laya", null, text, "ne", { style: "expressive" });
    const up20 = await runPair("sakhiya-laya", null, text, "ne", { pitch_shift: 0.2 });

    assert.equal(cosineSimilarity(base.rG.wav, zero.rG.wav), 1.0, "GGUF pitch_shift=0.0 must be bit-identical to baseline");
    assert.equal(cosineSimilarity(base.rO.wav, zero.rO.wav), 1.0, "ONNX pitch_shift=0.0 must be bit-identical to baseline");
    for (const [label, res] of [["expressive (+0.08)", expr], ["pitch_shift (+0.20)", up20]]) {
      assert.ok(res.rG.wav.length > 0 && res.rG.wav.every(Number.isFinite), `GGUF ${label} must be finite`);
      assert.ok(res.rO.wav.length > 0 && res.rO.wav.every(Number.isFinite), `ONNX ${label} must be finite`);
      const gVsBase = cosineSimilarity(base.rG.wav, res.rG.wav);
      const oVsBase = cosineSimilarity(base.rO.wav, res.rO.wav);
      assert.ok(gVsBase < 0.95, `GGUF ${label} must shift waveform from baseline (cos=${gVsBase.toFixed(6)})`);
      assert.ok(oVsBase < 0.95, `ONNX ${label} must shift waveform from baseline (cos=${oVsBase.toFixed(6)})`);
      assert.ok(res.cos >= 0.999, `GGUF vs ONNX ${label} parity failed (cos=${res.cos.toFixed(6)})`);
    }
    console.log(`PASS [pitch gate]: sakhiya-laya GGUF-vs-ONNX expressive cos=${expr.cos.toFixed(6)}, +0.20 cos=${up20.cos.toFixed(6)} (both >=0.999, shifted vs baseline).`);
  }
  console.log(`PASS [parity gate]: All ${TIERS.length} Laya tiers mastered GGUF-vs-ONNX min_cosine=${minCos.toFixed(6)} (>=0.9999), max_air_diff=${maxAirDiff.toFixed(4)} dB (<=0.1 dB).`);
}

async function testStreamingVocoderAndCancel() {
  // 1. Verify all 4 WASM JS wrappers export HEAP16, _sl_stream_start, _sl_stream_read_pcm16, and _sl_cancel
  const wasmDir = path.join(DOCS, "wasm");
  for (const name of [
    "sakhiya_laya_wasm.js",
    "sakhiya_laya_wasm_relaxed.js",
    "sakhiya_laya_wasm_mt.js",
    "sakhiya_laya_wasm_mt_relaxed.js",
  ]) {
    const jsSrc = fs.readFileSync(path.join(wasmDir, name), "utf-8");
    assert.ok(jsSrc.includes("HEAP16"), `${name} must export HEAP16`);
    assert.ok(jsSrc.includes("_sl_stream_start"), `${name} must export _sl_stream_start`);
    assert.ok(jsSrc.includes("_sl_stream_read_pcm16"), `${name} must export _sl_stream_read_pcm16`);
    assert.ok(jsSrc.includes("_sl_cancel"), `${name} must export _sl_cancel`);
  }

  function drainStream(sess, sliceSize) {
    const chunks = [];
    let total = 0;
    while (true) {
      const part = sess.readPcm16(sliceSize);
      assert.ok(part instanceof Int16Array, "readPcm16 must return Int16Array");
      if (part.length === 0) break;
      chunks.push(part);
      total += part.length;
    }
    const out = new Int16Array(total);
    let off = 0;
    for (const c of chunks) {
      out.set(c, off);
      off += c.length;
    }
    return out;
  }

  // 2. All Laya GGUF tiers: streaming raw parity vs synthesizeChunk, leveled slice-size invariance, and mid-stream cancel + reuse
  const factory = createWasmFactory();
  const sb = makeSandbox({ SakhiyaLayaWasm: () => factory({ wasmBinary: WASM_BIN }) });
  const mod = await sb.SakhiyaGGUF.getLayaModule();
  assert.ok(mod.HEAP16 instanceof Int16Array, "WASM module must expose HEAP16");
  assert.equal(typeof mod._sl_stream_start, "function");
  assert.equal(typeof mod._sl_stream_read_pcm16, "function");
  assert.equal(typeof mod._sl_cancel, "function");

  const isolatedStreams = {};
  for (const tier of TIERS) {
    const sess = await sb.SakhiyaGGUF.createLayaSession(GGUF_BYTES[tier]);
    const toks = CONFIGS[tier].lang === "en" ? EN_TOKENS : NE_TOKENS;
    const batch = sess.synthesizeChunk({ tokens: toks, seed: 42 });

    // Raw streaming parity vs batch synthesizeChunk
    const rawInfo = sess.startStream({ tokens: toks, seed: 42, raw: true });
    assert.equal(rawInfo.totalSamples, batch.wav.length, `${tier}: raw stream totalSamples mismatch`);
    assert.equal(rawInfo.durations.length, toks.length, `${tier}: stream durations length mismatch`);
    const rawPcm = drainStream(sess, 1024);
    assert.equal(rawPcm.length, rawInfo.totalSamples, `${tier}: drained raw PCM length mismatch`);
    assert.equal(sess.readPcm16(256).length, 0, `${tier}: readPcm16 after EOF must return empty`);

    const rawF32 = new Float32Array(rawPcm.length);
    for (let i = 0; i < rawPcm.length; i++) rawF32[i] = rawPcm[i] / 32767;
    const cos = cosineSimilarity(batch.wav, rawF32);
    assert.ok(cos >= 0.995, `${tier}: raw streaming vs batch cosine ${cos.toFixed(6)} < 0.995`);

    // Leveled streaming slice-size invariance (240 vs 4096)
    const lvlInfoA = sess.startStream({ tokens: toks, seed: 42, raw: false });
    const lvlA = drainStream(sess, 240);
    assert.equal(lvlA.length, lvlInfoA.totalSamples, `${tier}: leveled 240-slice length mismatch`);

    const lvlInfoB = sess.startStream({ tokens: toks, seed: 42, raw: false });
    const lvlB = drainStream(sess, 4096);
    assert.equal(lvlInfoB.totalSamples, lvlInfoA.totalSamples);
    assertArraysEqual(lvlA, lvlB, `${tier}: slice-size invariance`);

    if (tier === "sakhiya-laya" || tier === "sakhiya-laya-en") isolatedStreams[tier] = lvlA;

    // Mid-stream cancel stops next readPcm16 and leaves session reusable
    const midInfo = sess.startStream({ tokens: toks, seed: 42, raw: false });
    assert.ok(midInfo.totalSamples > 240);
    const firstSlice = sess.readPcm16(240);
    assert.equal(firstSlice.length, 240, `${tier}: first slice before cancel must return 240 samples`);
    sess.cancel();
    const afterCancel = sess.readPcm16(240);
    assert.equal(afterCancel.length, 0, `${tier}: readPcm16 after cancel must return 0 samples`);

    // Subsequent startStream and synthesizeChunk must reset cancel flag and match baseline bit-identically
    sess.startStream({ tokens: toks, seed: 42, raw: false });
    const reused = drainStream(sess, 2048);
    assertArraysEqual(reused, lvlA, `${tier}: post-cancel stream reuse`);
    const batchAfter = sess.synthesizeChunk({ tokens: toks, seed: 42 });
    assertArraysEqual(batchAfter.wav, batch.wav, `${tier}: post-cancel synthesizeChunk reuse`);

    sess.dispose();
  }

  // 3. Multi-session interleaved streaming isolation
  const sNe = await sb.SakhiyaGGUF.createLayaSession(GGUF_BYTES["sakhiya-laya"]);
  const sEn = await sb.SakhiyaGGUF.createLayaSession(GGUF_BYTES["sakhiya-laya-en"]);
  sNe.startStream({ tokens: NE_TOKENS, seed: 42, raw: false });
  sEn.startStream({ tokens: EN_TOKENS, seed: 42, raw: false });
  const neParts = [], enParts = [];
  while (true) {
    const a = sNe.readPcm16(600);
    const b = sEn.readPcm16(750);
    if (a.length > 0) neParts.push(a);
    if (b.length > 0) enParts.push(b);
    if (a.length === 0 && b.length === 0) break;
  }
  const concatI16 = (parts) => {
    const total = parts.reduce((s, p) => s + p.length, 0);
    const out = new Int16Array(total);
    let off = 0;
    for (const p of parts) { out.set(p, off); off += p.length; }
    return out;
  };
  assertArraysEqual(concatI16(neParts), isolatedStreams["sakhiya-laya"], "interleaved sakhiya-laya stream");
  assertArraysEqual(concatI16(enParts), isolatedStreams["sakhiya-laya-en"], "interleaved sakhiya-laya-en stream");
  sNe.dispose();
  sEn.dispose();

  // 4. Validation, dispose, and OOM guards for startStream & readPcm16
  let mallocCalls = 0, failFrom = Infinity;
  const heapU8 = new Uint8Array(65536);
  const heap16 = new Int16Array(heapU8.buffer);
  const heap32 = new Int32Array(heapU8.buffer);
  const heapF32 = new Float32Array(heapU8.buffer);
  heap32[0] = 0x12345678;
  const freed = [];
  let cancelCalls = 0;
  const mockMod = {
    HEAPU8: heapU8,
    HEAP16: heap16,
    HEAP32: heap32,
    HEAPF32: heapF32,
    _malloc() { mallocCalls++; return mallocCalls >= failFrom ? 0 : 1024 + mallocCalls * 256; },
    _free(p) { freed.push(p); },
    _sl_create_from_buffer: () => 1,
    _sl_destroy: () => {},
    _sl_get_sample_rate: () => 24000,
    _sl_get_channels: () => 64,
    _sl_get_durations_len: () => 0,
    _sl_get_durations_ptr: () => 0,
    _sl_get_hiss_len: () => 0,
    _sl_get_hiss_ptr: () => 0,
    _sl_stream_start: () => 480,
    _sl_stream_read_pcm16: () => 0,
    _sl_cancel: () => { cancelCalls++; },
  };
  const sbMock = makeSandbox({ SakhiyaLayaWasm: async () => mockMod });
  const mockSess = await sbMock.SakhiyaGGUF.createLayaSession(new Uint8Array([1, 2, 3, 4]));

  mallocCalls = 0;
  assert.throws(() => mockSess.startStream({ tokens: new Int32Array([2, 3]), stress: new Int32Array([0]) }), RangeError);
  assert.throws(() => mockSess.readPcm16(0), RangeError);
  assert.throws(() => mockSess.readPcm16(-10), RangeError);
  assert.throws(() => mockSess.readPcm16(1.5), RangeError);
  assert.equal(mallocCalls, 0, "_malloc must not be called on invalid startStream/readPcm16 inputs");

  mallocCalls = 0;
  freed.length = 0;
  failFrom = 2;
  assert.throws(() => mockSess.startStream({ tokens: new Int32Array([2, 3, 4]) }), /out of memory/i);
  assert.equal(heap32[0], 0x12345678, "Heap address 0 must not be corrupted on startStream OOM");
  assert.equal(freed.length, 1, "First allocation must be freed when second _malloc returns 0 in startStream");

  mallocCalls = 0;
  freed.length = 0;
  failFrom = 1;
  assert.throws(() => mockSess.readPcm16(256), /out of memory/i);
  assert.equal(heap32[0], 0x12345678, "Heap address 0 must not be corrupted on readPcm16 OOM");

  mockSess.cancel();
  assert.equal(cancelCalls, 1, "cancel() must invoke _sl_cancel");
  mockSess.dispose();
  assert.throws(() => mockSess.startStream({ tokens: new Int32Array([2, 3]) }), /disposed/i);
  assert.throws(() => mockSess.readPcm16(256), /disposed/i);
  mockSess.cancel(); // no-op after dispose
  assert.equal(cancelCalls, 1, "cancel() after dispose must be a no-op");

  // 5. Worker cancel message forwards to laya_gguf.cancel() and cancels cooperatively
  let workerLayaCancelCalls = 0;
  const workerPosted = [];
  const workerEnv = vm.createContext({
    console, URL, Promise, Map, Set, Float32Array, Uint8Array, performance: nodePerf,
    postMessage(msg) { workerPosted.push(msg); },
    importScripts() {
      workerEnv.SK = { load: () => Promise.resolve(), expand: t => t, normalizeAsync: async t => t, isLetter: () => false };
      workerEnv.STYLES = { neutral: { pause_scale: 1, pitch_scale: 1, pitch_shift: 0, energy_scale: 1 } };
      workerEnv.MC = { registerModel() {} };
      workerEnv.SakhiyaWeb = class {
        constructor() {
          this.sess = { laya_gguf: { cancel() { workerLayaCancelCalls++; } } };
          this.cfg = { sample_rate: 24000, default_speed: 1.0, model_rev: "r1", laya_sf: true };
          this.laya = true;
          this.loadMs = 1;
        }
        async init() {
          this.sess = { laya_gguf: { cancel() { workerLayaCancelCalls++; } } };
          this.laya = true;
        }
        async say(text) {
          return { wav: Float32Array.of(0.1, 0.2), sr: 24000, norm: text, phones: "p", clear_speech_applied: false };
        }
      };
    },
    fetch: async () => ({ ok: true, async json() { return { sample_rate: 24000, default_speed: 1.0, model_rev: "r1", laya_sf: true }; } }),
  });
  workerEnv.self = workerEnv;
  vm.runInContext(WORKER_SRC, workerEnv, { filename: "sakhiya-worker.js" });
  workerEnv.onmessage({ data: { type: "init", id: 1, base: "https://example.org/", ort: "https://ort.test/", v: "110", modelUrl: "https://example.org/models/sakhiya-laya/" } });
  await new Promise(r => setTimeout(r, 20));
  workerEnv.onmessage({ data: { type: "cancel", group: 5 } });
  assert.equal(workerLayaCancelCalls, 1, "worker cancel must forward to tts.sess.laya_gguf.cancel()");
  workerEnv.onmessage({ data: { type: "speak", id: 2, text: "नमस्ते।", opts: {}, group: 5 } });
  await new Promise(r => setTimeout(r, 20));
  assert.ok(workerPosted.some(m => m.type === "cancelled" && m.id === 2), "cancelled group speak must reply with cancelled");
}

async function testPitchShiftStreamingAndWorkerCancel() {
  function drainStream(sess, sliceSize) {
    const chunks = [];
    let total = 0;
    while (true) {
      const part = sess.readPcm16(sliceSize);
      if (part.length === 0) break;
      chunks.push(part);
      total += part.length;
    }
    const out = new Int16Array(total);
    let off = 0;
    for (const c of chunks) { out.set(c, off); off += c.length; }
    return out;
  }

  // 1. Pitch shift streaming parity across all Laya tiers: startStream({ pitchShift: 0.8 }) vs synthesizeChunk({ pitchShift: 0.8 }) >= 0.995
  const factory = createWasmFactory();
  const sb = makeSandbox({ SakhiyaLayaWasm: () => factory({ wasmBinary: WASM_BIN }) });
  let minPitchCos = 1.0;
  for (const tier of TIERS) {
    const sess = await sb.SakhiyaGGUF.createLayaSession(GGUF_BYTES[tier]);
    const toks = CONFIGS[tier].lang === "en" ? EN_TOKENS : NE_TOKENS;

    const batchShifted = sess.synthesizeChunk({ tokens: toks, seed: 42, pitchShift: 0.8 });
    sess.startStream({ tokens: toks, seed: 42, raw: true, pitchShift: 0.0 });
    const streamZero = drainStream(sess, 2400);
    const shiftInfo = sess.startStream({ tokens: toks, seed: 42, raw: true, pitchShift: 0.8 });
    assert.equal(shiftInfo.totalSamples, batchShifted.wav.length, `${tier}: pitchShift stream length mismatch`);
    const streamShifted = drainStream(sess, 2400);

    const zeroF32 = new Float32Array(streamZero.length);
    for (let i = 0; i < streamZero.length; i++) zeroF32[i] = streamZero[i] / 32767;
    const shiftedF32 = new Float32Array(streamShifted.length);
    for (let i = 0; i < streamShifted.length; i++) shiftedF32[i] = streamShifted[i] / 32767;

    const cosVsBatch = cosineSimilarity(batchShifted.wav, shiftedF32);
    const cosVsZero = cosineSimilarity(zeroF32, shiftedF32);
    assert.ok(cosVsBatch >= 0.995, `${tier}: startStream(pitchShift=0.8) vs synthesizeChunk cosine ${cosVsBatch.toFixed(6)} < 0.995`);
    assert.ok(cosVsZero < 0.95, `${tier}: startStream(pitchShift=0.8) must shift audio vs pitchShift=0.0 (cos=${cosVsZero.toFixed(6)})`);
    if (cosVsBatch < minPitchCos) minPitchCos = cosVsBatch;
    sess.dispose();
  }
  console.log(`PASS [stream pitch parity]: All ${TIERS.length} Laya tiers startStream(pitchShift=0.8) vs synthesizeChunk min_cosine=${minPitchCos.toFixed(6)} (>=0.995).`);

  // 2. tts.js slice streaming wiring + fallbacks (hidden-carrier, eval_clean, streamLaya: false)
  {
    const g2pSrc = fs.readFileSync(path.join(DOCS, "g2p.js"), "utf-8");
    const vocaSrc = fs.readFileSync(path.join(DOCS, "voca_frontend.js"), "utf-8");
    const frontendJson = JSON.parse(fs.readFileSync(path.join(DOCS, "data", "frontend.json"), "utf-8"));
    const ttsSb = makeSandbox({
      SakhiyaLayaWasm: () => createWasmFactory()({ wasmBinary: WASM_BIN }),
      fetch: async () => ({ ok: true, async json() { return frontendJson; } }),
    });
    vm.runInContext(g2pSrc, ttsSb, { filename: "g2p.js" });
    vm.runInContext(vocaSrc, ttsSb, { filename: "voca_frontend.js" });
    vm.runInContext(TTS_SRC, ttsSb, { filename: "tts.js" });
    await ttsSb.SK.load("https://example.org/data/frontend.json");
    if (!ttsSb.SK.normalizeAsync) ttsSb.SK.normalizeAsync = async (t) => ttsSb.SK.normalize(t);

    const realSess = await ttsSb.SakhiyaGGUF.createLayaSession(GGUF_BYTES["sakhiya-laya"]);
    let streamStartCalls = 0, readPcmCalls = 0, synthChunkCalls = 0, lastPitchShift = null;
    const wrappedSess = {
      ...realSess,
      startStream(opts) {
        streamStartCalls++;
        lastPitchShift = opts.pitchShift;
        return realSess.startStream(opts);
      },
      readPcm16(n) {
        readPcmCalls++;
        return realSess.readPcm16(n);
      },
      synthesizeChunk(opts) {
        synthChunkCalls++;
        return realSess.synthesizeChunk(opts);
      },
      cancel() { return realSess.cancel(); },
      masterAudio(w, o) { return realSess.masterAudio(w, o); },
      dispose() { return realSess.dispose(); },
    };

    const eng = new ttsSb.SakhiyaWeb();
    eng.cfg = structuredClone(CONFIGS["sakhiya-laya"]);
    eng.laya = true;
    eng.sess = { laya_gguf: wrappedSess };

    // Live streaming with onPcm16Slice + pitch_shift
    const slices = [];
    const rStream = await eng.say("नमस्ते नेपाल सुन्दर देश हो।", {
      lang: "ne",
      pitch_shift: 0.2,
      onPcm16Slice(pcm16) { slices.push(pcm16.slice()); },
    });
    assert.equal(rStream.streamed, true, "tts.js must stream non-hidden Laya chunks when onPcm16Slice is set");
    assert.equal(streamStartCalls, 1, "startStream must be called once");
    assert.ok(readPcmCalls >= 2, "readPcm16 must be called multiple times");
    assert.equal(synthChunkCalls, 0, "synthesizeChunk must not be called for streamed chunk");
    assert.ok(Math.abs(lastPitchShift - 0.2) < 1e-6, "pitch_shift must be forwarded to startStream");
    assert.ok(slices.length >= 2, "expected multiple 2400-sample PCM16 slices");
    assert.equal(slices[0].length, 2400, "first slice must be 2400 samples (100 ms)");
    const totalSliceSamples = slices.reduce((s, p) => s + p.length, 0);
    assert.equal(totalSliceSamples, rStream.wav.length, "streamed slices must sum to returned wav length");

    // eval_clean fallback -> synthesizeChunk
    streamStartCalls = readPcmCalls = synthChunkCalls = 0;
    const evalSlices = [];
    const rEval = await eng.say("नमस्ते नेपाल सुन्दर देश हो।", {
      lang: "ne",
      eval_clean: true,
      onPcm16Slice(pcm16) { evalSlices.push(pcm16); },
    });
    assert.equal(rEval.streamed, false, "eval_clean must not use streaming path");
    assert.equal(streamStartCalls, 0, "eval_clean must not call startStream");
    assert.equal(synthChunkCalls, 1, "eval_clean must fall back to synthesizeChunk");
    assert.equal(evalSlices.length, 0, "eval_clean must not emit streaming slices");

    // streamLaya: false toggle -> synthesizeChunk
    streamStartCalls = readPcmCalls = synthChunkCalls = 0;
    const toggleSlices = [];
    const rOff = await eng.say("नमस्ते नेपाल सुन्दर देश हो।", {
      lang: "ne",
      streamLaya: false,
      onPcm16Slice(pcm16) { toggleSlices.push(pcm16); },
    });
    assert.equal(rOff.streamed, false, "streamLaya: false must disable streaming");
    assert.equal(streamStartCalls, 0, "streamLaya: false must not call startStream");
    assert.equal(synthChunkCalls, 1, "streamLaya: false must fall back to synthesizeChunk");
    assert.equal(toggleSlices.length, 0);

    // Hidden-carrier single letter fallback -> synthesizeChunk
    streamStartCalls = readPcmCalls = synthChunkCalls = 0;
    const hidSlices = [];
    const rHid = await eng.say("क", {
      lang: "ne",
      onPcm16Slice(pcm16) { hidSlices.push(pcm16); },
    });
    assert.equal(rHid.streamed, false, "hidden-carrier chunk must not use startStream");
    assert.equal(streamStartCalls, 0, "hidden-carrier chunk must not call startStream");
    assert.ok(synthChunkCalls >= 1, "hidden-carrier chunk must fall back to synthesizeChunk");
    assert.equal(hidSlices.length, 0);
    assert.ok(rHid.wav.length > 0);

    wrappedSess.dispose();
  }

  // 3. sakhiya.js SAB cancel allocation + progressive slice scheduling + seek/wavBlob/exportCaptions/toggle
  {
    const sakhiyaSrc = fs.readFileSync(path.join(DOCS, "sakhiya.js"), "utf-8");
    const runSdkSliceTest = async (isolated) => {
      const sent = [], scheduled = [];
      let pendingFinish = null, sliceWorker = null;
      class MockWorker {
        constructor() { sliceWorker = this; }
        postMessage(msg) {
          sent.push(msg);
          if (msg.type === "init") {
            queueMicrotask(() => this.onmessage({ data: { id: msg.id, type: "ready", info: { sampleRate: 24000, controls: true } } }));
          } else if (msg.type === "speak") {
            if (msg.streamSlices) {
              queueMicrotask(() => {
                this.onmessage({ data: { id: msg.id, type: "slice", pcm16: new Int16Array(2400).fill(1000), sr: 24000 } });
                pendingFinish = () => {
                  this.onmessage({ data: { id: msg.id, type: "slice", pcm16: new Int16Array(1200).fill(2000), sr: 24000 } });
                  this.onmessage({ data: { id: msg.id, type: "audio", streamed: true, wav: new Float32Array(0), sr: 24000, norm: msg.text, ms: 5 } });
                };
              });
            } else {
              queueMicrotask(() => this.onmessage({ data: { id: msg.id, type: "audio", wav: new Float32Array(3600).fill(0.25), sr: 24000, norm: msg.text, ms: 5 } }));
            }
          }
        }
        terminate() {}
      }
      class MockCtx {
        currentTime = 0;
        destination = {};
        createBuffer(_, len, rate) { return { duration: len / rate, length: len, copyToChannel() {} }; }
        createBufferSource() {
          const rec = { startAt: null, dur: 0, stopped: false };
          return {
            set buffer(b) { rec.dur = b.duration; },
            connect() {},
            start(at) { rec.startAt = at; scheduled.push(rec); },
            stop() { rec.stopped = true; },
            disconnect() {},
          };
        }
        async close() {}
      }
      const sdkEnv = vm.createContext({
        Worker: MockWorker, URL, Blob, AudioContext: MockCtx, performance: nodePerf,
        document: {}, location: new URL("https://example.org/"), console,
        setTimeout: queueMicrotask, SharedArrayBuffer, Int32Array, Int16Array, Float32Array, Atomics,
        crossOriginIsolated: isolated,
      });
      sdkEnv.window = sdkEnv;
      vm.runInContext(sakhiyaSrc, sdkEnv, { filename: "sakhiya.js" });

      const voice = await sdkEnv.Sakhiya.load({ model: "sakhiya-laya" });
      const initMsg = sent.find(m => m.type === "init");
      if (isolated) {
        assert.ok(initMsg.cancelSab instanceof SharedArrayBuffer, "isolated origin must pass 4-byte cancelSab on init");
        assert.equal(initMsg.cancelSab.byteLength, 4);
      } else {
        assert.equal(initMsg.cancelSab, undefined, "non-isolated origin must not allocate cancelSab");
      }

      let startEvents = 0, chunkEvents = 0;
      const pb = voice.play("नमस्ते।");
      pb.on("start", () => startEvents++);
      pb.on("chunk", () => chunkEvents++);
      await new Promise(r => setTimeout(r, 10));
      assert.equal(startEvents, 1, "start event must fire on first PCM16 slice before chunk completes");
      assert.equal(chunkEvents, 0, "chunk event must not fire until final audio arrives");
      assert.equal(scheduled.length, 1, "first slice must be scheduled immediately");

      pendingFinish();
      await new Promise(r => setTimeout(r, 10));
      assert.equal(chunkEvents, 1, "chunk event must fire when streamed chunk completes");
      assert.equal(scheduled.length, 2, "second slice must be scheduled gaplessly");
      assert.ok(Math.abs(scheduled[1].startAt - (scheduled[0].startAt + scheduled[0].dur)) < 1e-6, "slices must be scheduled gaplessly");
      assert.equal(pb.getPcm16().totalSamples, 3600, "full PCM16 buffer must assemble all streamed slices");
      assert.equal(pb.wavBlob().size, 44 + 3600 * 2, "wavBlob() must include assembled streamed slices");
      const cap = pb.exportCaptions("vtt");
      assert.ok(cap.text.includes("नमस्ते।"), "exportCaptions() must remain intact");

      // pause / seek / resume must still work cleanly on assembled buffer
      pb.pause();
      assert.equal(pb.paused, true);
      pb.seek(0.05);
      assert.ok(Math.abs(pb.currentTime - 0.05) < 1e-6);
      pb.resume();
      assert.equal(pb.paused, false);

      // Mid-chunk cancel must write Atomics.store when isolated and post cancel message
      sent.length = 0;
      const pbCancel = voice.play("नमस्ते।");
      await new Promise(r => setTimeout(r, 10));
      pbCancel.cancel();
      assert.ok(sent.some(m => m.type === "cancel" && m.group > 0), "mid-chunk cancel() must post cancel message");
      if (isolated) {
        const view = new Int32Array(initMsg.cancelSab);
        assert.ok(Atomics.load(view, 0) > 0, "mid-chunk cancel() must write cancelled group to cancelSab via Atomics.store");
      }

      // streamLaya: false toggle omits streamSlices and has no ignored option warning
      sent.length = 0;
      const pbOff = voice.play("नमस्ते।", { streamLaya: false });
      assert.deepEqual([...pbOff.ignored], [], "streamLaya must be a recognized option");
      await new Promise(r => setTimeout(r, 10));
      const speakOff = sent.find(m => m.type === "speak");
      assert.equal(speakOff.streamSlices, undefined, "streamLaya: false must not set streamSlices");
      pbOff.cancel();
      voice.dispose();
      assert.ok(sliceWorker);
    };
    await runSdkSliceTest(true);
    await runSdkSliceTest(false);
  }

  // 4. 122-token benchmark TTFA gain + real worker_threads mid-chunk cancel latency (isolated SAB & non-isolated macrotask yield)
  {
    // Build a 122-token Nepali sequence for sakhiya-laya
    const body = Array.from(NE_TOKENS.slice(1, -1)); // 12 tokens
    const tok122 = [NE_TOKENS[0]];
    while (tok122.length < 121) tok122.push(body[(tok122.length - 1) % body.length]);
    tok122.push(NE_TOKENS[NE_TOKENS.length - 1]);
    const TOK_122 = Int32Array.from(tok122);
    assert.equal(TOK_122.length, 122);

    // Measure full synthesizeChunk vs first-slice TTFA on 122-token sakhiya-laya chunk
    const benchSb = makeSandbox({ SakhiyaLayaWasm: () => createWasmFactory()({ wasmBinary: WASM_BIN }) });
    const benchSess = await benchSb.SakhiyaGGUF.createLayaSession(GGUF_BYTES["sakhiya-laya"]);
    // Warmup
    benchSess.synthesizeChunk({ tokens: NE_TOKENS, seed: 42 });
    const tFull0 = nodePerf.now();
    const fullOut = benchSess.synthesizeChunk({ tokens: TOK_122, seed: 42 });
    const fullMs = nodePerf.now() - tFull0;
    const tSlice0 = nodePerf.now();
    const stInfo = benchSess.startStream({ tokens: TOK_122, seed: 42, raw: false, clearSpeech: false });
    const firstSlice = benchSess.readPcm16(2400);
    const firstSliceMs = nodePerf.now() - tSlice0;
    assert.equal(firstSlice.length, 2400);
    assert.ok(stInfo.totalSamples > 2400 * 10, "122-token chunk must span >10 slices");
    assert.ok(firstSliceMs < fullMs, `First-slice TTFA (${firstSliceMs.toFixed(1)} ms) must beat full synthesizeChunk (${fullMs.toFixed(1)} ms)`);
    console.log(`PASS [122-token TTFA]: full synthesizeChunk=${fullMs.toFixed(1)} ms vs first-slice TTFA=${firstSliceMs.toFixed(1)} ms (${(fullMs - firstSliceMs).toFixed(1)} ms faster, ${fullOut.wav.length} samples).`);
    benchSess.dispose();

    // Real Node worker_threads cancel latency test running actual sakhiya-worker.js + tts.js + gguf_session.js + WASM
    const workerHarness = `
      const { parentPort, workerData } = require("node:worker_threads");
      const fs = require("node:fs");
      const path = require("node:path");
      const vm = require("node:vm");
      const { performance } = require("node:perf_hooks");

      const DOCS = workerData.docsDir;
      const wasmJs = fs.readFileSync(path.join(DOCS, "wasm", "sakhiya_laya_wasm.js"), "utf-8");
      const wasmBin = fs.readFileSync(path.join(DOCS, "wasm", "sakhiya_laya_wasm.wasm"));
      const ggufBytes = fs.readFileSync(path.join(DOCS, "models", "sakhiya-laya", workerData.ggufFile));
      const cfgJson = JSON.parse(fs.readFileSync(path.join(DOCS, "models", "sakhiya-laya", "config.json"), "utf-8"));
      const frontendJson = JSON.parse(fs.readFileSync(path.join(DOCS, "data", "frontend.json"), "utf-8"));

      const factory = new Function("require", "__dirname", "__filename", wasmJs + "\\nreturn SakhiyaLayaWasm;")(
        require, path.join(DOCS, "wasm"), path.join(DOCS, "wasm", "sakhiya_laya_wasm.js")
      );

      const env = vm.createContext({
        console, URL, Promise, Map, Set, Array, Object, Number, String, Boolean, Math, JSON, Date, Error, RangeError,
        Uint8Array, Int16Array, Int32Array, Float32Array, BigInt, BigInt64Array, SharedArrayBuffer, Atomics,
        MessageChannel, setTimeout, clearTimeout, performance, encodeURIComponent,
        location: new URL("https://example.org/"),
        navigator: { hardwareConcurrency: 4 },
        WebAssembly,
        postMessage(msg, transfer) { parentPort.postMessage(msg, transfer); },
        importScripts(...urls) {
          for (const u of urls) {
            const name = u.split("?")[0].split("/").pop();
            if (name === "sakhiya_laya_wasm.js" || name === "sakhiya_laya_wasm_relaxed.js") {
              env.SakhiyaLayaWasm = () => factory({ wasmBinary: wasmBin });
              continue;
            }
            const src = fs.readFileSync(path.join(DOCS, name), "utf-8");
            vm.runInContext(src, env, { filename: name });
          }
        },
        async fetch(url) {
          const u = String(url);
          if (u.includes("frontend.json")) return { ok: true, async json() { return frontendJson; } };
          if (u.includes("config.json")) return { ok: true, async json() { return cfgJson; } };
          if (u.includes(".gguf")) {
            const ab = ggufBytes.buffer.slice(ggufBytes.byteOffset, ggufBytes.byteOffset + ggufBytes.byteLength);
            return { ok: true, headers: { get: () => String(ab.byteLength) }, async arrayBuffer() { return ab; } };
          }
          return { ok: false, status: 404 };
        },
      });
      env.self = env;
      env.window = env;
      env.globalThis = env;
      const workerSrc = fs.readFileSync(path.join(DOCS, "sakhiya-worker.js"), "utf-8");
      vm.runInContext(workerSrc, env, { filename: "sakhiya-worker.js" });

      // Inject 122-token mock into SK.vocaSymbols for deterministic benchmark length
      const origOnMsg = env.onmessage;
      parentPort.on("message", (data) => {
        if (data && data.type === "setFixedTokens") {
          const toks = Array.from(data.tokens);
          const syms = toks.map(id => cfgJson.symbols[id] || cfgJson.symbols[0]);
          const origVoca = env.SK.vocaSymbols;
          env.SK.vocaSymbols = (txt, lang) => {
            if (txt === "__BENCH_122__") return { sym: syms, stress: new Array(syms.length).fill(0) };
            return origVoca(txt, lang);
          };
          const origNorm = env.SK.normalizeAsync;
          env.SK.normalizeAsync = async (txt, lang) => txt === "__BENCH_122__" ? "__BENCH_122__" : origNorm(txt, lang);
          parentPort.postMessage({ type: "fixedTokensReady" });
          return;
        }
        origOnMsg({ data });
      });
    `;

    const runWorkerCancelTest = async (useSab) => {
      const w = new NodeWorker(workerHarness, {
        eval: true,
        workerData: { docsDir: DOCS, ggufFile: CONFIGS["sakhiya-laya"].gguf_file },
      });
      const sab = useSab ? new SharedArrayBuffer(4) : null;
      const cancelView = sab ? new Int32Array(sab) : null;
      const waitFor = (pred) => new Promise((resolve, reject) => {
        const onMsg = (m) => {
          if (m && m.type === "error") { w.off("message", onMsg); reject(new Error(m.message)); return; }
          if (pred(m)) { w.off("message", onMsg); resolve(m); }
        };
        w.on("message", onMsg);
      });
      try {
        const readyP = waitFor(m => m.type === "ready" && m.id === 1);
        w.postMessage({
          type: "init", id: 1, base: "https://example.org/", ort: "https://ort.test/", v: "110",
          modelUrl: "https://example.org/models/sakhiya-laya/",
          ...(sab ? { cancelSab: sab } : {}),
        });
        await readyP;

        const tokReadyP = waitFor(m => m.type === "fixedTokensReady");
        w.postMessage({ type: "setFixedTokens", tokens: TOK_122 });
        await tokReadyP;

        // Start streaming 122-token chunk and cancel right after first slice arrives
        let sliceCount = 0;
        let cancelSentAt = 0;
        const cancelResult = await new Promise((resolve, reject) => {
          const onMsg = (m) => {
            if (m.type === "slice" && m.id === 2) {
              sliceCount++;
              if (sliceCount === 1) {
                cancelSentAt = nodePerf.now();
                if (cancelView) Atomics.store(cancelView, 0, 1);
                w.postMessage({ type: "cancel", group: 1 });
              }
            } else if (m.type === "cancelled" && m.id === 2) {
              const cancelLatencyMs = nodePerf.now() - cancelSentAt;
              w.off("message", onMsg);
              resolve({ cancelLatencyMs, sliceCount });
            } else if (m.type === "audio" && m.id === 2) {
              w.off("message", onMsg);
              reject(new Error("Expected mid-chunk cancel, but chunk completed"));
            } else if (m.type === "error" && m.id === 2) {
              w.off("message", onMsg);
              reject(new Error(m.message));
            }
          };
          w.on("message", onMsg);
          w.postMessage({ type: "speak", id: 2, text: "__BENCH_122__", opts: { lang: "ne" }, group: 1, streamSlices: true });
        });

        const totalSlicesInFullChunk = Math.ceil(fullOut.wav.length / 2400);
        assert.ok(cancelResult.sliceCount < totalSlicesInFullChunk / 2,
          `Worker cancel (${useSab ? "SAB" : "non-SAB"}) must abort mid-stream (got ${cancelResult.sliceCount}/${totalSlicesInFullChunk} slices)`);
        assert.ok(cancelResult.cancelLatencyMs < 150,
          `Worker cancel (${useSab ? "SAB" : "non-SAB"}) latency ${cancelResult.cancelLatencyMs.toFixed(1)} ms exceeded 150 ms budget`);

        // Verify worker session is cleanly reusable for next speak group after cancel
        let reuseSlices = 0;
        const reuseDone = await new Promise((resolve, reject) => {
          const onMsg = (m) => {
            if (m.type === "slice" && m.id === 3) reuseSlices++;
            else if (m.type === "audio" && m.id === 3) { w.off("message", onMsg); resolve(m); }
            else if (m.type === "error" && m.id === 3) { w.off("message", onMsg); reject(new Error(m.message)); }
          };
          w.on("message", onMsg);
          w.postMessage({ type: "speak", id: 3, text: "नमस्ते।", opts: { lang: "ne" }, group: 2, streamSlices: true });
        });
        assert.equal(reuseDone.streamed, true, "post-cancel speak must stream cleanly");
        assert.ok(reuseSlices >= 1, "post-cancel speak must emit PCM16 slices");
        return cancelResult;
      } finally {
        await w.terminate();
      }
    };

    const sabRes = await runWorkerCancelTest(true);
    const nonSabRes = await runWorkerCancelTest(false);
    console.log(`PASS [worker cancel]: SAB cancel=${sabRes.cancelLatencyMs.toFixed(1)} ms (${sabRes.sliceCount} slices), non-SAB cancel=${nonSabRes.cancelLatencyMs.toFixed(1)} ms (${nonSabRes.sliceCount} slices).`);
  }
}

await testAllTiersAndIsolation();
await testValidationOomAndVersioning();
await testEngineSelection();
await testRelaxedBuildMatchesPlain();
await testTtsJsGgufFirstAndOnnxFallback();
await testMasterAudioValidationAndOom();
await testMasterAudioParityAndRtfGate();
await testWasmBinaryMetadataAndDeessGate();
await testWasmMasteringRoutingAndWorker();
await testMtWasmFallbackAndOrtWorkerThreads();
await testVoiceSwitchAndMtPoolRegression();
await testMasteredGgufVsOnnxParityGate();
await testStreamingVocoderAndCancel();
await testPitchShiftStreamingAndWorkerCancel();
console.log(`PASS: All ${TIERS.length} Laya GGUF tiers, multi-session isolation, streaming vocoder & cancel, pitch-shift streaming parity, worker slice streaming & SAB/non-SAB cancel latency, dispose, validation, OOM, versioning, tts.js GGUF-first/ONNX-fallback, WASM mastering parity (>=0.999 cos), binary metadata & 10s de-esser gate, mastered GGUF-vs-ONNX parity gate (>=0.9999 cos, <=0.1 dB air), routing, MT/relaxed/ST fallback, ORT worker threads, voice-switch MT pool/heap regression, and 1-thread RTF gate tests succeeded.`);
