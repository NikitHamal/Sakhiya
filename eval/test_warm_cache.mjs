#!/usr/bin/env node
/**
 * Regression tests for config-driven Cache Storage warming in Sakhiya.warm and MC.warm.
 *
 * Verifies:
 *   0. Every tier in tiers.json has a model file whose size matches int8_bytes.
 *   1. Cold-start trace: Sakhiya.warm("v2b") followed by tts.init("tiny", "models/v2b/")
 *      issues exactly one model fetch and stores it in sakhiya-models-v2.
 *   2. Returning visit: with the model already in sakhiya-models-v2, warm + tts.init transfers 0 model bytes.
 *   3. Versioned model (config.json sets model_rev): warm fetches ?r=<model_rev>, never the bare URL,
 *      and a revision bump evicts the stale revision.
 *   4. Legacy unversioned single_graph model caches models/v2b/model.q8_0.gguf in sakhiya-models-v2.
 *   5. Standalone embed (no window.MC, Cache Storage available) uses caches.open("sakhiya-models-v2").
 *   6. No-Cache-Storage fallback (no window.MC, no caches) fetches the versioned URL at low priority.
 *   7. Error resilience: config.json failure, QuotaExceededError on cache.put, and offline mode
 *      produce zero unhandled rejections and never request unversioned weights.
 *   8. Static runtime/frontend assets (wasm/sakhiya_voca_wasm.js, .wasm, data/frontend.json)
 *      remain prefetched at low priority.
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DOCS = path.resolve(__dirname, "..", "docs");

const MODELCACHE_SRC = fs.readFileSync(path.join(DOCS, "modelcache.js"), "utf-8");
const SAKHIYA_SRC = fs.readFileSync(path.join(DOCS, "sakhiya.js"), "utf-8");
const TTS_SRC = fs.readFileSync(path.join(DOCS, "tts.js"), "utf-8");

// Versioned-model path: Sakhiya 2's real single_graph config with a test model_rev.
const V3_CONFIG = { ...JSON.parse(fs.readFileSync(path.join(DOCS, "models", "sakhiya-2", "config.json"), "utf-8")), model_rev: "r1" };
const V2B_CONFIG = JSON.parse(fs.readFileSync(path.join(DOCS, "models", "v2b", "config.json"), "utf-8"));
const TIERS_JSON = JSON.parse(fs.readFileSync(path.join(DOCS, "tiers.json"), "utf-8"));
const TIERS = TIERS_JSON.tiers;
const MANIFEST_BY_ID = new Map((TIERS_JSON.manifest_v1?.models || []).map(m => [m.id, m]));
for (const t of TIERS) {
  const parts = MANIFEST_BY_ID.get(t.id)?.artifacts?.parts;
  if (Array.isArray(parts) && parts.length) {
    let totalBytes = 0;
    for (const part of parts) {
      const fp = path.join(DOCS, t.dir, part);
      assert.ok(fs.existsSync(fp), `tiers.json lists ${t.id} part ${part} but ${fp} is missing`);
      totalBytes += fs.statSync(fp).size;
    }
    assert.equal(t.int8_bytes, totalBytes, `Expected ${t.id} int8_bytes in tiers.json to match sum of artifact parts`);
  } else {
    const onnx = path.join(DOCS, t.dir, "model.int8.onnx");
    assert.ok(fs.existsSync(onnx), `tiers.json lists ${t.id} but ${onnx} is missing`);
    assert.equal(t.int8_bytes, fs.statSync(onnx).size, `Expected ${t.id} int8_bytes in tiers.json to match model.int8.onnx size`);
  }
  if (t.gguf_file) assert.ok(fs.existsSync(path.join(DOCS, t.dir, t.gguf_file)), `tiers.json lists ${t.id}/${t.gguf_file} but the file is missing`);
}
const V3_BYTES = TIERS.find(t => t.id === "sakhiya-2").int8_bytes;
assert.equal(V3_CONFIG.single_graph, true, "Expected sakhiya-2 single_graph to be true");

const ORIGIN = "https://sakhiya.test/app/";
const HF_V2B_BASE = "https://huggingface.co/NikitHamal/sakhiya-2/resolve/main/";
const HF_LITE_BASE = "https://huggingface.co/NikitHamal/sakhiya-2-lite/resolve/main/";
const V3_REV_URL = `${HF_LITE_BASE}model.q8_0.gguf?r=${encodeURIComponent(V3_CONFIG.model_rev)}`;

class MockHeaders {
  constructor(init = {}) {
    this._map = new Map();
    for (const [k, v] of Object.entries(init)) this._map.set(k.toLowerCase(), String(v));
  }
  get(k) { return this._map.get(String(k).toLowerCase()) ?? null; }
}

class MockResponse {
  constructor(body, init = {}) {
    this._body = body;
    this.status = init.status ?? 200;
    this.ok = this.status >= 200 && this.status < 300;
    this.headers = new MockHeaders(init.headers || {});
  }
  async json() {
    if (typeof this._body === "string") return JSON.parse(this._body);
    return structuredClone(this._body);
  }
  async arrayBuffer() {
    if (this._body instanceof ArrayBuffer) return this._body.slice(0);
    if (ArrayBuffer.isView(this._body)) {
      return this._body.buffer.slice(this._body.byteOffset, this._body.byteOffset + this._body.byteLength);
    }
    return new ArrayBuffer(0);
  }
  clone() {
    return new MockResponse(this._body, {
      status: this.status,
      headers: Object.fromEntries(this.headers._map.entries()),
    });
  }
}

function createMockCaches({ failPut = false } = {}) {
  const buckets = new Map();
  function normKey(urlOrReq) {
    const raw = typeof urlOrReq === "string" ? urlOrReq : urlOrReq.url;
    return new URL(raw, ORIGIN).href;
  }
  const cachesApi = {
    _buckets: buckets,
    async open(name) {
      if (!buckets.has(name)) buckets.set(name, new Map());
      const store = buckets.get(name);
      return {
        async match(req) {
          const hit = store.get(normKey(req));
          return hit ? hit.clone() : undefined;
        },
        async put(req, res) {
          if (failPut) throw new Error("QuotaExceededError");
          store.set(normKey(req), res.clone());
        },
        async keys() {
          return [...store.keys()].map(url => ({ url }));
        },
        async delete(req) {
          return store.delete(normKey(req));
        },
      };
    },
    async delete(name) {
      return buckets.delete(name);
    },
  };
  return cachesApi;
}

async function flushAsync(turns = 12) {
  for (let i = 0; i < turns; i++) {
    await new Promise(r => setImmediate(r));
  }
}

function createEnv({
  withMC = true,
  withCaches = true,
  failPut = false,
  existingCaches = null,
  configs = { "micro-am2": V3_CONFIG, v2b: V2B_CONFIG },
  modelSizes = { "micro-am2": V3_BYTES, v2b: 10503489 },
  failConfig = false,
  offline = false,
} = {}) {
  const fetches = [];
  const cachesApi = withCaches ? (existingCaches || createMockCaches({ failPut })) : undefined;

  async function mockFetch(url, opts = {}) {
    const abs = new URL(url, ORIGIN).href;
    fetches.push({ url, abs, opts: { ...opts } });
    if (offline) throw new TypeError("Failed to fetch");

    const parsed = new URL(abs);
    function modelKeyFromPath(pathname, suffix) {
      const localMatch = pathname.match(new RegExp(`/models/([^/]+)/${suffix}$`));
      if (localMatch) return localMatch[1];
      const hfMatch = pathname.match(new RegExp(`/NikitHamal/([^/]+)/resolve/main/${suffix}$`));
      if (hfMatch) {
        if (hfMatch[1] === "sakhiya-2") return "v2b";
        if (hfMatch[1] === "sakhiya-2-lite") return "micro-am2";
        return hfMatch[1];
      }
      return null;
    }
    if (parsed.pathname.endsWith("/config.json")) {
      if (failConfig === "throw") throw new TypeError("Network error");
      if (failConfig === "500") return new MockResponse("err", { status: 500 });
      if (failConfig === "badjson") return new MockResponse("{not-json", { status: 200 });
      const key = modelKeyFromPath(parsed.pathname, "config\\.json");
      if (key && configs[key]) {
        return new MockResponse(JSON.stringify(configs[key]), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      return new MockResponse("not found", { status: 404 });
    }

    if (parsed.pathname.endsWith(".gguf")) {
      const key = modelKeyFromPath(parsed.pathname, "model\\.q8_0\\.gguf");
      const size = (key && modelSizes[key]) || 1024;
      const buf = new ArrayBuffer(size);
      new Uint8Array(buf)[0] = 42;
      return new MockResponse(buf, {
        status: 200,
        headers: {
          "content-type": "application/octet-stream",
          "content-length": String(size),
        },
      });
    }

    return new MockResponse("{}", { status: 200, headers: { "content-type": "application/json" } });
  }

  const idleQueue = [];
  const ortSessions = [];
  const mockOrt = {
    env: { wasm: { wasmPaths: "", numThreads: 1 } },
    InferenceSession: {
      async create(bytes, opts) {
        ortSessions.push({ byteLength: bytes.byteLength, opts });
        return { inputNames: ["ids", "dur_mult"] };
      },
    },
  };

  const sandbox = {
    console,
    URL,
    Promise,
    Map,
    Set,
    Float32Array,
    Uint8Array,
    Uint32Array,
    ArrayBuffer,
    DataView,
    Math,
    BigInt,
    performance: { now: () => 0 },
    navigator: { hardwareConcurrency: 2, storage: { persist: async () => true, persisted: async () => true } },
    location: { origin: new URL(ORIGIN).origin, href: ORIGIN },
    document: { currentScript: { src: ORIGIN + "sakhiya.js?v=94" } },
    Response: MockResponse,
    fetch: mockFetch,
    caches: cachesApi,
    ort: mockOrt,
    SakhiyaGGUF: { async createSession(bytes) { ortSessions.push({ byteLength: bytes.byteLength, gguf: true }); return { _isGGUF: true, inputNames: ["ids", "dur_mult"] }; } },
    requestIdleCallback: fn => { idleQueue.push(fn); },
    setTimeout: fn => { idleQueue.push(fn); return 1; },
  };
  sandbox.window = sandbox;
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);

  if (withMC) vm.runInContext(MODELCACHE_SRC, sandbox, { filename: "modelcache.js" });
  vm.runInContext(SAKHIYA_SRC, sandbox, { filename: "sakhiya.js" });
  vm.runInContext(TTS_SRC, sandbox, { filename: "tts.js" });

  // Run queued idle/timer callbacks until warming settles: nothing queued and the model fetch (if any) is in Cache Storage.
  async function runIdle() {
    for (let round = 0; round < 400; round++) {
      while (idleQueue.length) idleQueue.shift()();
      await flushAsync();
      if (idleQueue.length) continue;
      const models = fetches.filter(f => f.abs.includes(".gguf") && !offline);
      if (!models.length || !cachesApi || failPut) break;
      const bucket = cachesApi._buckets.get("sakhiya-models-v2");
      if (bucket && models.every(f => bucket.has(f.abs))) break;
    }
    await flushAsync();
  }

  return { sandbox, fetches, cachesApi, ortSessions, runIdle };
}

const unhandled = [];
process.on("unhandledRejection", err => unhandled.push(err));

// ---- Test 1: Cold-start trace (Sakhiya.warm("v2b") -> tts.init("tiny", HF_V2B_BASE)) ----
{
  const V2B_URL = HF_V2B_BASE + "model.q8_0.gguf?r=" + V2B_CONFIG.model_rev, V2B_BYTES = fs.statSync(path.join(DOCS, "models", "v2b", "model.q8_0.gguf")).size;
  const env = createEnv({ modelSizes: { v2b: V2B_BYTES } });
  env.sandbox.Sakhiya.warm("v2b");
  await env.runIdle();

  env.sandbox.MC.registerModel(HF_V2B_BASE, V2B_CONFIG.model_rev);
  const tts = new env.sandbox.SakhiyaWeb();
  await tts.init("tiny", HF_V2B_BASE);

  const onnxFetches = env.fetches.filter(f => f.abs.includes(".gguf"));
  assert.equal(onnxFetches.length, 1, `Expected exactly 1 model fetch on cold start, got ${onnxFetches.length}: ${JSON.stringify(onnxFetches)}`);
  assert.equal(onnxFetches[0].abs, V2B_URL);
  assert.equal(env.fetches.filter(f => f.abs.includes(".onnx")).length, 0, "With the GGUF engine available, nothing should fall back to the ONNX model");
  assert.equal(onnxFetches[0].opts.mode, "cors");
  assert.equal(onnxFetches[0].opts.priority, "low");

  const configFetches = env.fetches.filter(f => f.abs === HF_V2B_BASE + "config.json");
  assert.ok(configFetches.length >= 1 && configFetches[0].opts.cache === "no-cache", "Sakhiya.warm must fetch config.json with cache: no-cache");

  // Static assets and versioned worker scripts are prefetched at low priority
  const fetchedByUrl = new Map(env.fetches.map(f => [f.abs, f]));
  const vMatch = SAKHIYA_SRC.match(/var\s+DEFAULT_V\s*=\s*"([^"]+)"/);
  const assetV = vMatch ? vMatch[1] : "107";
  const expectedStatic = [
    ORIGIN + "sakhiya-worker.js?v=" + assetV,
    ORIGIN + "gguf_session.js?v=" + assetV,
    ORIGIN + "laya_sf.js?v=" + assetV,
    ORIGIN + "g2p.js?v=" + assetV,
    ORIGIN + "voca_frontend.js?v=" + assetV,
    ORIGIN + "prosody.js?v=" + assetV,
    ORIGIN + "mixed.js?v=" + assetV,
    ORIGIN + "roman.js?v=" + assetV,
    ORIGIN + "modelcache.js?v=" + assetV,
    ORIGIN + "tts.js?v=" + assetV,
    ORIGIN + "wasm/sakhiya_voca_wasm.js",
    ORIGIN + "wasm/sakhiya_voca_wasm.wasm",
    ORIGIN + "data/frontend.json",
  ];
  for (const url of expectedStatic) {
    const rec = fetchedByUrl.get(url);
    assert.ok(rec, `Expected static/worker prefetch for ${url}`);
    assert.equal(rec.opts.mode, "cors", `Expected mode: cors for ${url}`);
    assert.equal(rec.opts.priority, "low", `Expected priority: low for ${url}`);
  }

  const bucket = env.cachesApi._buckets.get("sakhiya-models-v2");
  assert.ok(bucket, "Expected sakhiya-models-v2 Cache Storage bucket to exist");
  assert.deepEqual([...bucket.keys()], [V2B_URL]);
  assert.equal(env.ortSessions.length, 1);
  assert.equal(env.ortSessions[0].byteLength, V2B_BYTES);

  // ---- Test 2: Returning visit (same Cache Storage, fresh session) transfers 0 model bytes ----
  const env2 = createEnv({ existingCaches: env.cachesApi, modelSizes: { v2b: V2B_BYTES } });
  env2.sandbox.Sakhiya.warm("v2b");
  await env2.runIdle();
  env2.sandbox.MC.registerModel(HF_V2B_BASE, V2B_CONFIG.model_rev);
  const tts2 = new env2.sandbox.SakhiyaWeb();
  await tts2.init("tiny", HF_V2B_BASE);
  assert.equal(env2.fetches.filter(f => f.abs.includes(".gguf")).length, 0, "Expected 0 model fetches on returning visit");
  assert.equal(env2.ortSessions.length, 1);
  assert.equal(env2.ortSessions[0].byteLength, V2B_BYTES);
}

// ---- Test 3: Versioned model: warm fetches ?r=<model_rev>, never the bare URL; a revision bump evicts the stale one ----
{
  const env = createEnv();
  env.sandbox.Sakhiya.warm("micro-am2");
  await env.runIdle();
  const onnx = env.fetches.filter(f => f.abs.includes(".gguf"));
  assert.equal(onnx.length, 1);
  assert.equal(onnx[0].abs, V3_REV_URL);
  assert.equal(env.fetches.filter(f => f.abs === HF_LITE_BASE + "model.q8_0.gguf").length, 0, "warm must not request the unversioned URL when model_rev is set");
  assert.deepEqual([...env.cachesApi._buckets.get("sakhiya-models-v2").keys()], [V3_REV_URL]);

  const env3 = createEnv({ existingCaches: env.cachesApi, configs: { "micro-am2": { ...V3_CONFIG, model_rev: "r2" } } });
  env3.sandbox.Sakhiya.warm("micro-am2");
  await env3.runIdle();
  const onnx3 = env3.fetches.filter(f => f.abs.includes(".gguf"));
  assert.equal(onnx3.length, 1, "Expected 1 fetch for bumped revision");
  assert.equal(onnx3[0].abs, HF_LITE_BASE + "model.q8_0.gguf?r=r2");
  assert.deepEqual([...env3.cachesApi._buckets.get("sakhiya-models-v2").keys()], [HF_LITE_BASE + "model.q8_0.gguf?r=r2"], "Stale revision must be evicted");
}

// ---- Test 4: Unversioned model (v2b, no model_rev) ----
{
  const env = createEnv({ configs: { v2b: { ...V2B_CONFIG, model_rev: undefined } } });
  env.sandbox.Sakhiya.warm("v2b");
  await env.runIdle();

  const onnxFetches = env.fetches.filter(f => f.abs.includes(".gguf"));
  assert.equal(onnxFetches.length, 1);
  assert.equal(onnxFetches[0].abs, HF_V2B_BASE + "model.q8_0.gguf");
  assert.deepEqual(
    [...env.cachesApi._buckets.get("sakhiya-models-v2").keys()],
    [HF_V2B_BASE + "model.q8_0.gguf"]
  );
}

// ---- Test 5: Standalone embed without window.MC (uses caches.open("sakhiya-models-v2")) ----
{
  const env = createEnv({ withMC: false, withCaches: true });
  assert.equal(env.sandbox.MC, undefined);
  env.sandbox.Sakhiya.warm("micro-am2");
  await env.runIdle();

  const onnxFetches = env.fetches.filter(f => f.abs.includes(".gguf"));
  assert.equal(onnxFetches.length, 1);
  assert.equal(onnxFetches[0].abs, V3_REV_URL);
  assert.deepEqual(
    [...env.cachesApi._buckets.get("sakhiya-models-v2").keys()],
    [V3_REV_URL]
  );

  // Returning visit without MC skips network fetch on Cache Storage hit
  const envHit = createEnv({ withMC: false, withCaches: true, existingCaches: env.cachesApi });
  envHit.sandbox.Sakhiya.warm("micro-am2");
  await envHit.runIdle();
  assert.equal(envHit.fetches.filter(f => f.abs.includes(".gguf")).length, 0);

  // Revision bump without MC evicts stale revision
  const envRev = createEnv({
    withMC: false,
    withCaches: true,
    existingCaches: env.cachesApi,
    configs: { "micro-am2": { ...V3_CONFIG, model_rev: "clean30k" } },
  });
  envRev.sandbox.Sakhiya.warm("sakhiya-2-lite");
  await envRev.runIdle();
  assert.deepEqual(
    [...envRev.cachesApi._buckets.get("sakhiya-models-v2").keys()],
    [HF_LITE_BASE + "model.q8_0.gguf?r=clean30k"]
  );
}

// ---- Test 6: No window.MC and no Cache Storage -> low-priority fetch on versioned URL ----
{
  const env = createEnv({ withMC: false, withCaches: false });
  env.sandbox.Sakhiya.warm("micro-am2");
  await env.runIdle();

  const onnxFetches = env.fetches.filter(f => f.abs.includes(".gguf"));
  assert.equal(onnxFetches.length, 1);
  assert.equal(onnxFetches[0].abs, V3_REV_URL);
  assert.equal(onnxFetches[0].opts.mode, "cors");
  assert.equal(onnxFetches[0].opts.priority, "low");
}

// ---- Test 7: Error resilience (config.json failures, QuotaExceededError, offline) ----
for (const failConfig of ["throw", "500", "badjson"]) {
  const env = createEnv({ failConfig });
  env.sandbox.Sakhiya.warm("micro-am2");
  await env.runIdle();
  assert.equal(env.fetches.filter(f => f.abs.includes(".gguf")).length, 0, `No model fetch expected when config.json fails (${failConfig})`);
}
{
  const env = createEnv({ failPut: true });
  env.sandbox.Sakhiya.warm("micro-am2");
  await env.runIdle();
  assert.equal(env.fetches.filter(f => f.abs.includes(".gguf")).length, 1);
}
{
  const env = createEnv({ offline: true });
  env.sandbox.Sakhiya.warm("micro-am2");
  await env.runIdle();
}
{
  const env = createEnv({ withMC: false, failPut: true });
  env.sandbox.Sakhiya.warm("micro-am2");
  await env.runIdle();
}

// ---- Test 8: SakhiyaWeb.init overlaps SakhiyaGGUF.preload() with modelBytes() and falls back to ONNX on preload failure ----
{
  const events = [];
  const env = createEnv({ withMC: false, withCaches: false });
  let resolveModelFetch;
  const origFetch = env.sandbox.fetch;
  env.sandbox.fetch = async (url, opts) => {
    const abs = new URL(url, ORIGIN).href;
    if (abs.endsWith(".gguf")) {
      events.push("gguf:start");
      await new Promise(r => { resolveModelFetch = r; });
      events.push("gguf:end");
    }
    return origFetch(url, opts);
  };
  let resolvePreload;
  env.sandbox.SakhiyaGGUF = {
    preload() {
      events.push("preload:start");
      return new Promise(r => { resolvePreload = r; });
    },
    async createSession(bytes) {
      events.push("createSession");
      env.ortSessions.push({ byteLength: bytes.byteLength, gguf: true });
      return { _isGGUF: true, inputNames: ["ids", "dur_mult"] };
    },
  };
  const tts = new env.sandbox.SakhiyaWeb();
  const initP = tts.init("tiny", "models/v2b/");
  await flushAsync(4);
  assert.deepEqual(events.slice(0, 2), ["gguf:start", "preload:start"], "Expected GGUF download and WASM preload to start concurrently");
  resolvePreload({});
  resolveModelFetch();
  await initP;
  assert.equal(events[events.length - 1], "createSession");
}
{
  const env = createEnv({ withMC: false, withCaches: false });
  let createSessionCalls = 0;
  env.sandbox.SakhiyaGGUF = {
    preload() { return Promise.reject(new Error("WASM preload failed")); },
    async createSession() { createSessionCalls++; return { _isGGUF: true }; },
  };
  const tts = new env.sandbox.SakhiyaWeb();
  await tts.init("tiny", "models/v2b/");
  assert.equal(createSessionCalls, 0, "Should skip createSession and fall back to ONNX when preload fails");
  assert.equal(env.ortSessions.length, 1, "Expected ONNX fallback session after preload failure");
  assert.ok(!env.ortSessions[0].gguf, "Expected fallback session to be ONNX");
}

await flushAsync();
assert.equal(unhandled.length, 0, `Unexpected unhandled rejections: ${unhandled.map(String).join("; ")}`);

console.log("PASS: config-driven Cache Storage warming regression tests succeeded.");
