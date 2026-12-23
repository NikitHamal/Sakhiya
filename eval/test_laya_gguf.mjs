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
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DOCS = path.resolve(__dirname, "..", "docs");

const GGUF_SESSION_SRC = fs.readFileSync(path.join(DOCS, "gguf_session.js"), "utf-8");
const TTS_SRC = fs.readFileSync(path.join(DOCS, "tts.js"), "utf-8");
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
  await eng1.disposeSessions();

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

await testAllTiersAndIsolation();
await testValidationOomAndVersioning();
await testEngineSelection();
await testRelaxedBuildMatchesPlain();
await testTtsJsGgufFirstAndOnnxFallback();
console.log(`PASS: All ${TIERS.length} Laya GGUF tiers, multi-session isolation, dispose, validation, OOM, versioning, and tts.js GGUF-first/ONNX-fallback tests succeeded.`);
