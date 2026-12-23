#!/usr/bin/env node
/**
 * Regression tests and simulated cold-load benchmark for parallel ONNX runtime
 * and model downloads in SakhiyaWeb.init (`laya_sf` and `studio_flow`).
 *
 * Verifies:
 *   1. `laya_sf`: `_ensureOrt()` and both ONNX model downloads start concurrently
 *      before any resolves; `importScripts` runs only after `ort.wasm.min.js` fetch
 *      completes; ONNX sessions compile sequentially (`c_enc` then `c_dec`) with
 *      preserved session keys, query strings, and instance flags.
 *   2. `studio_flow`: `_ensureOrt()` and all 3 ONNX model downloads start concurrently
 *      before any resolves; sessions compile sequentially (`s_bb`, `s_cfm`, `s_voc`)
 *      with preserved query strings (`?rev=` and default `?v=101`) and instance flags.
 *   3. `_ensureOrt()` edge cases: in-flight promise deduplication, fallback to direct
 *      `importScripts` when `fetch` fails (CORS/network), and clearing cached promise
 *      on error so retries succeed.
 *   4. Multi-file aggregated `onProgress`: monotonic `loaded`, deferred `total` until
 *      all files report `total > 0` or finish, missing `Content-Length` handling
 *      (`total: 0` while streaming), mixed cached/uncached (`cached: false`), and
 *      all-cached (`cached: true` only when every file is cached).
 *   5. Error propagation on failed parallel fetch: rejects cleanly with zero
 *      unhandled rejections and no partial `variant` or `sess` state.
 *   6. `createSessionWithFallback` retry from `graphOptimizationLevel: "all"` to `"basic"`.
 *   7. Simulated cold-load wall-time benchmark comparing sequential sum vs parallel
 *      max-download + sequential-compile latency for `studio_flow` and `laya_sf`.
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DOCS = path.resolve(__dirname, "..", "docs");
const TTS_SRC = fs.readFileSync(path.join(DOCS, "tts.js"), "utf-8");

const LAYA_CFG = JSON.parse(fs.readFileSync(path.join(DOCS, "models", "sakhiya-laya", "config.json"), "utf-8"));
const STUDIO_CFG = JSON.parse(fs.readFileSync(path.join(DOCS, "..", "eval", "fixtures", "flow_voice.config.json"), "utf-8"));

const ORIGIN = "https://sakhiya.test/app/";
const ORT_BASE = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const ORT_SCRIPT_URL = ORT_BASE + "ort.wasm.min.js";

function deferred() {
  let resolve, reject;
  const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}

async function flushAsync(turns = 10) {
  for (let i = 0; i < turns; i++) {
    await new Promise(r => setImmediate(r));
  }
}

function sleep(ms) {
  return new Promise(r => setTimeout(r, ms));
}

function makeMockResponse(body, { status = 200, headers = {} } = {}) {
  const hdrs = new Map(Object.entries(headers).map(([k, v]) => [k.toLowerCase(), String(v)]));
  return {
    status,
    ok: status >= 200 && status < 300,
    headers: { get: k => hdrs.get(String(k).toLowerCase()) ?? null },
    async json() {
      return typeof body === "string" ? JSON.parse(body) : structuredClone(body);
    },
    async arrayBuffer() {
      if (body instanceof ArrayBuffer) return body.slice(0);
      if (ArrayBuffer.isView(body)) return body.buffer.slice(body.byteOffset, body.byteOffset + body.byteLength);
      if (typeof body === "string") return new TextEncoder().encode(body).buffer;
      return new ArrayBuffer(0);
    },
    async text() {
      return typeof body === "string" ? body : "";
    },
  };
}

function createWorkerSandbox({ fetch: fetchImpl, mcGet: mcGetImpl, importScriptsImpl, ortFactory, initialOrt = undefined }) {
  const importCalls = [];
  const sandbox = {
    console: { ...console, warn: () => {} },
    URL,
    Promise,
    Map,
    Set,
    Float32Array,
    Uint8Array,
    Uint32Array,
    BigInt64Array,
    ArrayBuffer,
    DataView,
    Math,
    BigInt,
    Number,
    performance,
    setTimeout,
    clearTimeout,
    navigator: { hardwareConcurrency: 4 },
    location: { origin: new URL(ORIGIN).origin, href: ORIGIN },
    SAKHIYA_ORT: ORT_BASE,
    fetch: fetchImpl,
    importScripts(url) {
      importCalls.push(url);
      if (importScriptsImpl) return importScriptsImpl(url, sandbox);
      sandbox.ort = ortFactory();
    },
    ort: initialOrt,
    MC: mcGetImpl ? { get: mcGetImpl } : undefined,
  };
  sandbox.window = sandbox;
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(TTS_SRC, sandbox, { filename: "tts.js" });
  return { sandbox, importCalls };
}

const unhandled = [];
process.on("unhandledRejection", err => unhandled.push(err));

// ---- Test 1: laya_sf starts _ensureOrt() and both ONNX downloads concurrently, compiles sequentially ----
{
  const started = [];
  const ortFetchDef = deferred();
  const encDef = deferred();
  const decDef = deferred();
  const compileLog = [];
  let activeCompiles = 0;

  const { sandbox, importCalls } = createWorkerSandbox({
    async fetch(url) {
      if (url === ORT_SCRIPT_URL) {
        started.push("ort:fetch");
        await ortFetchDef.promise;
        return makeMockResponse("/* ort */", { headers: { "content-type": "application/javascript" } });
      }
      if (url.endsWith("config.json")) {
        return makeMockResponse(LAYA_CFG, { headers: { "content-type": "application/json" } });
      }
      throw new Error("Unexpected fetch: " + url);
    },
    async mcGet(url, _warming, onProgress) {
      started.push("mc:" + url);
      if (url.includes("laya_enc")) {
        if (onProgress) onProgress({ loaded: 0, total: 2000, cached: false, url });
        await encDef.promise;
        if (onProgress) onProgress({ loaded: 2000, total: 2000, cached: false, url });
        const b = new Uint8Array(2000); b[0] = 1;
        return b.buffer;
      }
      if (url.includes("laya_dec")) {
        if (onProgress) onProgress({ loaded: 0, total: 3000, cached: false, url });
        await decDef.promise;
        if (onProgress) onProgress({ loaded: 3000, total: 3000, cached: false, url });
        const b = new Uint8Array(3000); b[0] = 2;
        return b.buffer;
      }
      throw new Error("Unexpected MC.get: " + url);
    },
    ortFactory() {
      return {
        env: { wasm: { wasmPaths: "", numThreads: 0 } },
        InferenceSession: {
          async create(bytes, opts) {
            activeCompiles++;
            assert.equal(activeCompiles, 1, "ONNX session compilation must remain sequential");
            compileLog.push({ tag: bytes[0], len: bytes.byteLength, opt: opts.graphOptimizationLevel });
            await flushAsync(2);
            activeCompiles--;
            return { _tag: bytes[0], _len: bytes.byteLength };
          },
        },
      };
    },
  });

  const progress = [];
  const tts = new sandbox.SakhiyaWeb();
  const initP = tts.init("tiny", "models/sakhiya-laya/", p => progress.push({ ...p }));
  await flushAsync(4);

  const expectedEnc = `models/sakhiya-laya/${LAYA_CFG.enc_file}?rev=${LAYA_CFG.model_rev}`;
  const expectedDec = `models/sakhiya-laya/${LAYA_CFG.dec_file}?rev=${LAYA_CFG.model_rev}`;
  assert.deepEqual(started, ["ort:fetch", "mc:" + expectedEnc, "mc:" + expectedDec],
    "Expected _ensureOrt() and both laya_sf ONNX downloads to start before any resolves");
  assert.equal(importCalls.length, 0, "importScripts must not run before ort.wasm.min.js fetch completes");

  // Resolve out of order (dec before enc before ort) to confirm deterministic compile order
  decDef.resolve();
  await flushAsync(2);
  encDef.resolve();
  await flushAsync(2);
  ortFetchDef.resolve();
  await initP;

  assert.deepEqual(importCalls, [ORT_SCRIPT_URL]);
  assert.equal(sandbox.ort.env.wasm.wasmPaths, ORT_BASE);
  assert.equal(sandbox.ort.env.wasm.numThreads, 1);
  assert.deepEqual(compileLog, [
    { tag: 1, len: 2000, opt: "all" },
    { tag: 2, len: 3000, opt: "all" },
  ], "Expected deterministic sequential compilation: c_enc then c_dec");
  assert.equal(tts.sess.c_enc._tag, 1);
  assert.equal(tts.sess.c_dec._tag, 2);
  assert.equal(tts.laya, true);
  assert.equal(tts.studio, false);
  assert.equal(tts.variant, "tiny");
  assert.ok(typeof tts.loadMs === "number" && tts.loadMs >= 0);
  assert.deepEqual(progress[progress.length - 1], {
    loaded: 5000,
    total: 5000,
    cached: false,
    part: 2,
    parts: 2,
    phase: "initializing",
  });
}

// ---- Test 2: studio_flow starts _ensureOrt() and all 3 ONNX downloads concurrently, compiles sequentially ----
{
  const started = [];
  const ortFetchDef = deferred();
  const bbDef = deferred();
  const cfmDef = deferred();
  const vocDef = deferred();
  const compileLog = [];
  let activeCompiles = 0;

  const { sandbox, importCalls } = createWorkerSandbox({
    async fetch(url) {
      if (url === ORT_SCRIPT_URL) {
        started.push("ort:fetch");
        await ortFetchDef.promise;
        return makeMockResponse("/* ort */");
      }
      if (url.endsWith("config.json")) {
        return makeMockResponse(STUDIO_CFG);
      }
      throw new Error("Unexpected fetch: " + url);
    },
    async mcGet(url, _warming, onProgress) {
      started.push("mc:" + url);
      const spec = url.includes("backbone") ? { def: bbDef, size: 4000, tag: 11 }
        : url.includes("cfm") ? { def: cfmDef, size: 6000, tag: 22 }
        : { def: vocDef, size: 3000, tag: 33 };
      if (onProgress) onProgress({ loaded: 0, total: spec.size, cached: false, url });
      await spec.def.promise;
      if (onProgress) onProgress({ loaded: spec.size, total: spec.size, cached: false, url });
      const b = new Uint8Array(spec.size); b[0] = spec.tag;
      return b.buffer;
    },
    ortFactory() {
      return {
        env: { wasm: { wasmPaths: "", numThreads: 0 } },
        InferenceSession: {
          async create(bytes, opts) {
            activeCompiles++;
            assert.equal(activeCompiles, 1, "ONNX session compilation must remain sequential");
            compileLog.push({ tag: bytes[0], len: bytes.byteLength, opt: opts.graphOptimizationLevel });
            await flushAsync(2);
            activeCompiles--;
            return { _tag: bytes[0], _len: bytes.byteLength };
          },
        },
      };
    },
  });

  const tts = new sandbox.SakhiyaWeb();
  const initP = tts.init("tiny", "models/sakhiya-studio-mini/");
  await flushAsync(4);

  const sv = `?rev=${STUDIO_CFG.model_rev}`;
  assert.deepEqual(started, [
    "ort:fetch",
    `mc:models/sakhiya-studio-mini/${STUDIO_CFG.backbone_file}${sv}`,
    `mc:models/sakhiya-studio-mini/${STUDIO_CFG.cfm_file}${sv}`,
    `mc:models/sakhiya-studio-mini/${STUDIO_CFG.vocos_file}${sv}`,
  ], "Expected _ensureOrt() and all 3 studio_flow ONNX downloads to start before any resolves");
  assert.equal(importCalls.length, 0);

  vocDef.resolve();
  cfmDef.resolve();
  ortFetchDef.resolve();
  bbDef.resolve();
  await initP;

  assert.deepEqual(importCalls, [ORT_SCRIPT_URL]);
  assert.deepEqual(compileLog, [
    { tag: 11, len: 4000, opt: "all" },
    { tag: 22, len: 6000, opt: "all" },
    { tag: 33, len: 3000, opt: "all" },
  ], "Expected deterministic sequential compilation: s_bb, s_cfm, s_voc");
  assert.equal(tts.sess.s_bb._tag, 11);
  assert.equal(tts.sess.s_cfm._tag, 22);
  assert.equal(tts.sess.s_voc._tag, 33);
  assert.equal(tts.studio, true);
  assert.equal(tts.laya, false);
  assert.equal(tts.variant, "tiny");
}

// ---- Test 3: _ensureOrt() deduplication, fetch-failure fallback, and error recovery ----
{
  let fetchCount = 0;
  const ortFetchDef = deferred();
  const { sandbox, importCalls } = createWorkerSandbox({
    async fetch(url) {
      assert.equal(url, ORT_SCRIPT_URL);
      fetchCount++;
      await ortFetchDef.promise;
      return makeMockResponse("/* ort */");
    },
    ortFactory() {
      return { env: { wasm: { wasmPaths: "", numThreads: 0 } }, InferenceSession: { create: async () => ({}) } };
    },
  });

  const tts = new sandbox.SakhiyaWeb();
  const p1 = tts._ensureOrt();
  const p2 = tts._ensureOrt();
  assert.strictEqual(p1, p2, "_ensureOrt() must return the same in-flight promise");
  await flushAsync(2);
  assert.equal(fetchCount, 1);
  ortFetchDef.resolve();
  await Promise.all([p1, p2]);
  assert.equal(importCalls.length, 1);
}

// Fetch failure (CORS/network) falls back to direct importScripts
{
  const { sandbox, importCalls } = createWorkerSandbox({
    async fetch() { throw new TypeError("CORS error"); },
    ortFactory() {
      return { env: { wasm: { wasmPaths: "", numThreads: 0 } }, InferenceSession: { create: async () => ({}) } };
    },
  });
  const tts = new sandbox.SakhiyaWeb();
  await tts._ensureOrt();
  assert.deepEqual(importCalls, [ORT_SCRIPT_URL]);
  assert.equal(sandbox.ort.env.wasm.wasmPaths, ORT_BASE);
}

// importScripts failure clears cached promise so retry succeeds
{
  let attempts = 0;
  const { sandbox, importCalls } = createWorkerSandbox({
    async fetch() { return makeMockResponse("/* ort */"); },
    importScriptsImpl(_url, sb) {
      attempts++;
      if (attempts === 1) throw new Error("importScripts failed");
      sb.ort = { env: { wasm: { wasmPaths: "", numThreads: 0 } }, InferenceSession: { create: async () => ({}) } };
    },
  });
  const tts = new sandbox.SakhiyaWeb();
  await assert.rejects(() => tts._ensureOrt(), /importScripts failed/);
  await tts._ensureOrt();
  assert.equal(importCalls.length, 2, "Expected retry after clearing failed _ensureOrt() promise");
  assert.equal(sandbox.ort.env.wasm.wasmPaths, ORT_BASE);
}

// ---- Test 4: Aggregated onProgress (streaming, missing Content-Length, mixed cache, all cached) ----
// 4a. Streaming with Content-Length across 3 files: monotonic loaded, deferred total, no premature completion
{
  const steps = { bb: [deferred(), deferred()], cfm: [deferred(), deferred()], voc: [deferred(), deferred()] };
  const { sandbox } = createWorkerSandbox({
    async fetch(url) {
      if (url === ORT_SCRIPT_URL) return makeMockResponse("/* ort */");
      if (url.endsWith("config.json")) return makeMockResponse(STUDIO_CFG);
      throw new Error("Unexpected fetch: " + url);
    },
    async mcGet(url, _warming, onProgress) {
      const key = url.includes("backbone") ? "bb" : url.includes("cfm") ? "cfm" : "voc";
      const total = key === "bb" ? 1000 : key === "cfm" ? 2000 : 3000;
      const [s1, s2] = steps[key];
      await s1.promise;
      onProgress({ loaded: 0, total, cached: false, url });
      onProgress({ loaded: total / 2, total, cached: false, url });
      await s2.promise;
      onProgress({ loaded: total, total, cached: false, url });
      return new ArrayBuffer(total);
    },
    ortFactory() {
      return { env: { wasm: {} }, InferenceSession: { create: async () => ({}) } };
    },
  });

  const events = [];
  const tts = new sandbox.SakhiyaWeb();
  const initP = tts.init("tiny", "models/sakhiya-studio-mini/", p => events.push({ ...p }));
  await flushAsync(4);

  // File 1 & 2 start, file 3 hasn't reported total yet -> total must stay 0
  steps.bb[0].resolve();
  await flushAsync(2);
  assert.equal(events[events.length - 1].total, 0, "total must stay 0 until all files report total");
  steps.cfm[0].resolve();
  await flushAsync(2);
  assert.equal(events[events.length - 1].total, 0, "total must stay 0 while 3rd file has not reported total");
  // Even if bb finishes completely before voc reports total, total must stay 0
  steps.bb[1].resolve();
  await flushAsync(2);
  assert.equal(events[events.length - 1].total, 0, "total must stay 0 until all files report total or finish");
  assert.equal(events[events.length - 1].loaded, 2000);

  // Now voc reports total -> combined total becomes 6000, loaded < total
  steps.voc[0].resolve();
  await flushAsync(2);
  assert.equal(events[events.length - 1].total, 6000);
  assert.equal(events[events.length - 1].loaded, 3500);
  assert.ok(events[events.length - 1].loaded < events[events.length - 1].total);

  steps.cfm[1].resolve();
  steps.voc[1].resolve();
  await initP;

  // Verify monotonic loaded and only final initializing event signals completion
  for (let i = 1; i < events.length; i++) {
    assert.ok(events[i].loaded >= events[i - 1].loaded, `loaded must be monotonic: ${JSON.stringify(events)}`);
  }
  const initEvents = events.filter(e => e.phase === "initializing");
  assert.equal(initEvents.length, 1, "Only final event should report phase='initializing'");
  assert.deepEqual(initEvents[0], {
    loaded: 6000,
    total: 6000,
    cached: false,
    part: 3,
    parts: 3,
    phase: "initializing",
  });
}

// 4b. Missing Content-Length on one file: total remains 0 while streaming, resolves to sum when done
{
  const encDone = deferred();
  const decChunk = deferred();
  const decDone = deferred();
  const { sandbox } = createWorkerSandbox({
    async fetch(url) {
      if (url === ORT_SCRIPT_URL) return makeMockResponse("/* ort */");
      if (url.endsWith("config.json")) return makeMockResponse(LAYA_CFG);
      throw new Error("Unexpected fetch: " + url);
    },
    async mcGet(url, _warming, onProgress) {
      if (url.includes("laya_enc")) {
        onProgress({ loaded: 0, total: 1000, cached: false, url });
        await encDone.promise;
        onProgress({ loaded: 1000, total: 1000, cached: false, url });
        return new ArrayBuffer(1000);
      }
      // Missing Content-Length (total: 0)
      onProgress({ loaded: 0, total: 0, cached: false, url });
      await decChunk.promise;
      onProgress({ loaded: 700, total: 0, cached: false, url });
      await decDone.promise;
      onProgress({ loaded: 1500, total: 0, cached: false, url });
      return new ArrayBuffer(1500);
    },
    ortFactory() {
      return { env: { wasm: {} }, InferenceSession: { create: async () => ({}) } };
    },
  });

  const events = [];
  const tts = new sandbox.SakhiyaWeb();
  const initP = tts.init("tiny", "models/sakhiya-laya/", p => events.push({ ...p }));
  await flushAsync(4);

  encDone.resolve();
  decChunk.resolve();
  await flushAsync(4);
  assert.equal(events[events.length - 1].loaded, 1700);
  assert.equal(events[events.length - 1].total, 0, "total must remain 0 while file without Content-Length is streaming");

  decDone.resolve();
  await initP;
  assert.deepEqual(events[events.length - 1], {
    loaded: 2500,
    total: 2500,
    cached: false,
    part: 2,
    parts: 2,
    phase: "initializing",
  });
}

// 4c. All files cached -> cached: true only once all files report cached
{
  const f0 = deferred(), f1 = deferred();
  const { sandbox } = createWorkerSandbox({
    async fetch(url) {
      if (url === ORT_SCRIPT_URL) return makeMockResponse("/* ort */");
      if (url.endsWith("config.json")) return makeMockResponse(LAYA_CFG);
      throw new Error("Unexpected fetch: " + url);
    },
    async mcGet(url, _warming, onProgress) {
      if (url.includes("laya_enc")) {
        await f0.promise;
        onProgress({ loaded: 1200, total: 1200, cached: true, url });
        return new ArrayBuffer(1200);
      }
      await f1.promise;
      onProgress({ loaded: 1800, total: 1800, cached: true, url });
      return new ArrayBuffer(1800);
    },
    ortFactory() {
      return { env: { wasm: {} }, InferenceSession: { create: async () => ({}) } };
    },
  });

  const events = [];
  const tts = new sandbox.SakhiyaWeb();
  const initP = tts.init("tiny", "models/sakhiya-laya/", p => events.push({ ...p }));
  await flushAsync(4);

  f0.resolve();
  await flushAsync(2);
  assert.equal(events[events.length - 1].cached, false, "cached must stay false until all files load from cache");
  assert.equal(events[events.length - 1].total, 0);

  f1.resolve();
  await initP;
  assert.deepEqual(events[events.length - 1], {
    loaded: 3000,
    total: 3000,
    cached: true,
    part: 2,
    parts: 2,
    phase: "initializing",
  });
}

// 4d. Mixed cached + network -> cached stays false
{
  const { sandbox } = createWorkerSandbox({
    async fetch(url) {
      if (url === ORT_SCRIPT_URL) return makeMockResponse("/* ort */");
      if (url.endsWith("config.json")) return makeMockResponse(LAYA_CFG);
      throw new Error("Unexpected fetch: " + url);
    },
    async mcGet(url, _warming, onProgress) {
      const cached = url.includes("laya_enc");
      const size = cached ? 1200 : 1800;
      onProgress({ loaded: size, total: size, cached, url });
      return new ArrayBuffer(size);
    },
    ortFactory() {
      return { env: { wasm: {} }, InferenceSession: { create: async () => ({}) } };
    },
  });
  const events = [];
  const tts = new sandbox.SakhiyaWeb();
  await tts.init("tiny", "models/sakhiya-laya/", p => events.push({ ...p }));
  assert.ok(events.every(e => e.cached === false), "cached must be false if any file was fetched over network");
  assert.deepEqual(events[events.length - 1], {
    loaded: 3000,
    total: 3000,
    cached: false,
    part: 2,
    parts: 2,
    phase: "initializing",
  });
}

// 4e. expectedTotal > 0 provides immediate total while parallel downloads stream
{
  const f0 = deferred(), f1 = deferred();
  const { sandbox } = createWorkerSandbox({
    async fetch(url) {
      if (url === ORT_SCRIPT_URL) return makeMockResponse("/* ort */");
      if (url.endsWith("config.json")) return makeMockResponse(LAYA_CFG);
      throw new Error("Unexpected fetch: " + url);
    },
    async mcGet(url, _warming, onProgress) {
      if (url.includes("laya_enc")) {
        onProgress({ loaded: 500, total: 1000, cached: false, url });
        await f0.promise;
        onProgress({ loaded: 1000, total: 1000, cached: false, url });
        return new ArrayBuffer(1000);
      }
      await f1.promise;
      onProgress({ loaded: 2000, total: 2000, cached: false, url });
      return new ArrayBuffer(2000);
    },
    ortFactory() {
      return { env: { wasm: {} }, InferenceSession: { create: async () => ({}) } };
    },
  });

  const events = [];
  const tts = new sandbox.SakhiyaWeb();
  const initP = tts.init("tiny", "models/sakhiya-laya/", p => events.push({ ...p }), 3000);
  await flushAsync(4);
  assert.equal(events[events.length - 1].loaded, 500);
  assert.equal(events[events.length - 1].total, 3000);
  assert.equal(events[events.length - 1].phase, "downloading");
  f0.resolve();
  f1.resolve();
  await initP;
  assert.deepEqual(events[events.length - 1], {
    loaded: 3000,
    total: 3000,
    cached: false,
    part: 2,
    parts: 2,
    phase: "initializing",
  });
}

// ---- Test 5: Error propagation on failed parallel fetch ----
{
  let createCalls = 0;
  const { sandbox } = createWorkerSandbox({
    async fetch(url) {
      if (url === ORT_SCRIPT_URL) return makeMockResponse("/* ort */");
      if (url.endsWith("config.json")) return makeMockResponse(STUDIO_CFG);
      throw new Error("Unexpected fetch: " + url);
    },
    async mcGet(url) {
      if (url.includes("cfm")) throw new Error("HTTP 503 " + url);
      return new ArrayBuffer(1024);
    },
    ortFactory() {
      return {
        env: { wasm: {} },
        InferenceSession: {
          async create() { createCalls++; return {}; },
        },
      };
    },
  });

  const tts = new sandbox.SakhiyaWeb();
  await assert.rejects(() => tts.init("tiny", "models/sakhiya-studio-mini/"), /HTTP 503/);
  assert.equal(tts.variant, null, "variant must remain null on failed init");
  assert.equal(tts.studio, undefined, "studio flag must not be set on failed init");
  assert.deepEqual(Object.keys(tts.sess), [], "sess must not be partially populated on failed download");
  assert.equal(createCalls, 0, "InferenceSession.create must not be called when a download fails");
}

// ---- Test 6: createSessionWithFallback retries with graphOptimizationLevel="basic" ----
{
  const optsSeen = [];
  const { sandbox } = createWorkerSandbox({
    async fetch(url) {
      if (url === ORT_SCRIPT_URL) return makeMockResponse("/* ort */");
      if (url.endsWith("config.json")) return makeMockResponse({ ...LAYA_CFG, model_rev: undefined });
      throw new Error("Unexpected fetch: " + url);
    },
    async mcGet(url) {
      assert.ok(url.endsWith("?v=106"), "Expected default laya ?v=106 cache-busting query string when model_rev is absent");
      return new ArrayBuffer(512);
    },
    ortFactory() {
      let n = 0;
      return {
        env: { wasm: {} },
        InferenceSession: {
          async create(_bytes, opts) {
            optsSeen.push(opts.graphOptimizationLevel);
            n++;
            if (n === 1) throw new Error("all-opt unsupported");
            return { opt: opts.graphOptimizationLevel };
          },
        },
      };
    },
  });

  const tts = new sandbox.SakhiyaWeb();
  await tts.init("tiny", "models/sakhiya-laya/");
  assert.deepEqual(optsSeen, ["all", "basic", "all"]);
  assert.equal(tts.sess.c_enc.opt, "basic");
  assert.equal(tts.sess.c_dec.opt, "all");
}

// ---- Test 7: Simulated cold-load wall-time benchmark ----
async function runBenchmark(label, cfg, base, delays, compileMs) {
  const { sandbox } = createWorkerSandbox({
    async fetch(url) {
      if (url === ORT_SCRIPT_URL) {
        await sleep(delays.ort);
        return makeMockResponse("/* ort */");
      }
      if (url.endsWith("config.json")) return makeMockResponse(cfg);
      throw new Error("Unexpected fetch: " + url);
    },
    async mcGet(url) {
      const key = Object.keys(delays).find(k => k !== "ort" && url.includes(k));
      await sleep(delays[key]);
      return new ArrayBuffer(1024);
    },
    ortFactory() {
      return {
        env: { wasm: {} },
        InferenceSession: {
          async create() {
            await sleep(compileMs);
            return {};
          },
        },
      };
    },
  });

  const tts = new sandbox.SakhiyaWeb();
  const t0 = performance.now();
  await tts.init("tiny", base);
  const parallelMs = performance.now() - t0;

  const downloadVals = Object.values(delays);
  const numModels = downloadVals.length - 1;
  const sequentialBaselineMs = downloadVals.reduce((a, b) => a + b, 0) + numModels * compileMs;
  const theoreticalParallelMs = Math.max(...downloadVals) + numModels * compileMs;
  assert.ok(
    parallelMs < sequentialBaselineMs * 0.8,
    `${label}: expected parallel load (${parallelMs.toFixed(1)} ms) to be significantly faster than sequential sum (${sequentialBaselineMs} ms)`
  );
  console.log(
    `BENCH ${label}: sequential_sum=${sequentialBaselineMs}ms theoretical_parallel=${theoreticalParallelMs}ms measured_parallel=${parallelMs.toFixed(1)}ms`
  );
}

await runBenchmark(
  "studio_flow (sakhiya-studio-mini)",
  STUDIO_CFG,
  "models/sakhiya-studio-mini/",
  { ort: 40, backbone: 60, cfm: 80, vocos: 50 },
  15
);
await runBenchmark(
  "laya_sf (sakhiya-laya)",
  LAYA_CFG,
  "models/sakhiya-laya/",
  { ort: 40, laya_enc: 55, laya_dec: 75 },
  15
);

await flushAsync();
assert.equal(unhandled.length, 0, `Unexpected unhandled rejections: ${unhandled.map(String).join("; ")}`);

console.log("PASS: parallel ONNX runtime and model download regression tests succeeded.");
