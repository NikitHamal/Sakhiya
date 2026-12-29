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
const GGUF_SESSION_SRC = fs.readFileSync(path.join(DOCS, "gguf_session.js"), "utf-8");

// Versioned-model path: Sakhiya 2's real single_graph config with a test model_rev.
const V3_CONFIG = { ...JSON.parse(fs.readFileSync(path.join(DOCS, "models", "sakhiya-2", "config.json"), "utf-8")), model_rev: "r1" };
const V2B_CONFIG = JSON.parse(fs.readFileSync(path.join(DOCS, "models", "v2b", "config.json"), "utf-8"));
const LAYA_CONFIG = JSON.parse(fs.readFileSync(path.join(DOCS, "models", "sakhiya-laya", "config.json"), "utf-8"));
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
  configs = { "micro-am2": V3_CONFIG, v2b: V2B_CONFIG, "sakhiya-laya": LAYA_CONFIG },
  modelSizes = { "micro-am2": V3_BYTES, v2b: 10503489, "sakhiya-laya": 4715712 },
  failConfig = false,
  offline = false,
  crossOriginIsolated = false,
  withSharedArrayBuffer = true,
  withAtomics = true,
  relaxedSimd = null,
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
    crossOriginIsolated,
  };
  if (!withSharedArrayBuffer) sandbox.SharedArrayBuffer = undefined;
  if (!withAtomics) sandbox.Atomics = undefined;
  if (typeof relaxedSimd === "boolean") {
    sandbox.WebAssembly = { validate: () => relaxedSimd };
  }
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
    ORIGIN + "wasm/sakhiya_voca_wasm.js?v=" + assetV,
    ORIGIN + "wasm/sakhiya_voca_wasm.wasm?v=" + assetV,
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
  const env = createEnv({ failConfig, crossOriginIsolated: true });
  env.sandbox.Sakhiya.warm("micro-am2");
  await env.runIdle();
  assert.equal(env.fetches.filter(f => f.abs.includes(".gguf")).length, 0, `No model fetch expected when config.json fails (${failConfig})`);
  assert.equal(env.fetches.filter(f => f.abs.includes("/wasm/")).length, 0, `No WASM prefetch expected when config.json fails (${failConfig})`);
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

// ---- Test 9: resolveModelUrls, app.js tierForUrl/renderStorage, MC.cachedBytes, and getVoice warm-reload on HF URLs ----
{
  const APP_SRC = fs.readFileSync(path.join(DOCS, "app.js"), "utf-8");
  const env = createEnv({ withMC: true, withCaches: true });
  const { Sakhiya, MC } = env.sandbox;

  // HF-hosted tiers resolve to [HF, local]; local-only tiers (like sakhiya-laya-v2) resolve to [local]
  const LOCAL_ONLY_TIERS = new Set();
  assert.equal(typeof Sakhiya.resolveModelUrls, "function", "Sakhiya.resolveModelUrls must be exported");
  for (const t of TIERS) {
    const urls = Sakhiya.resolveModelUrls(ORIGIN, t.id);
    if (LOCAL_ONLY_TIERS.has(t.id)) {
      assert.equal(urls.length, 1, `Expected [localUrl] for local-only tier ${t.id}`);
      assert.equal(urls[0], `${ORIGIN}${t.dir}`);
    } else {
      assert.equal(urls.length, 2, `Expected [primaryUrl, fallbackUrl] for ${t.id}`);
      assert.equal(urls[0], `https://huggingface.co/NikitHamal/${t.id}/resolve/main/`);
      assert.equal(urls[1], `${ORIGIN}${t.dir}`);
    }
  }

  // Seed Cache Storage with HF weight URLs for all 7 tiers
  const cache = await env.cachesApi.open("sakhiya-models-v2");
  for (const t of TIERS) {
    const hfBase = Sakhiya.resolveModelUrls(ORIGIN, t.id)[0];
    const weightUrl = `${hfBase}model.int8.onnx`;
    const buf = new ArrayBuffer(t.int8_bytes);
    await cache.put(weightUrl, new MockResponse(buf, {
      status: 200,
      headers: { "content-length": String(t.int8_bytes), "content-type": "application/octet-stream" },
    }));
  }

  // Verify MC.cachedBytes works with both string and array prefixes on HF URLs
  for (const t of TIERS) {
    const urls = Sakhiya.resolveModelUrls(ORIGIN, t.id);
    assert.equal(await MC.cachedBytes(urls), t.int8_bytes, `MC.cachedBytes(array) failed for ${t.id}`);
    assert.equal(await MC.cachedBytes(urls[0]), t.int8_bytes, `MC.cachedBytes(string) failed for ${t.id}`);
  }

  // Load docs/app.js in a lightweight DOM harness and verify tierForUrl, renderStorage, and getVoice
  const nodes = new Map();
  class MockEl {
    constructor(tag = "div") {
      this.tag = tag;
      this.className = "";
      this._innerHTML = "";
      this.textContent = "";
      this.value = "";
      this.hidden = false;
      this.dataset = {};
      this.children = [];
      this.attributes = {};
      this.classList = {
        _set: new Set(),
        add(c) { this._set.add(c); },
        remove(c) { this._set.delete(c); },
        toggle(c, f) { if (f === undefined) { if (this._set.has(c)) this._set.delete(c); else this._set.add(c); } else if (f) this._set.add(c); else this._set.delete(c); },
        contains(c) { return this._set.has(c); },
      };
    }
    get innerHTML() { return this._innerHTML; }
    set innerHTML(v) { this._innerHTML = String(v); if (!v) this.children = []; }
    get lastElementChild() { return this.children[this.children.length - 1] || null; }
    setAttribute(k, v) { this.attributes[k] = String(v); }
    appendChild(c) { this.children.push(c); return c; }
    querySelector(sel) {
      if (sel === "button" || sel === "[data-try]" || sel === "input" || sel === "summary") {
        if (!this._btn) this._btn = new MockEl("button");
        return this._btn;
      }
      return new MockEl("span");
    }
    addEventListener() {}
    dispatchEvent() {}
    contains() { return false; }
    focus() {}
    click() { if (this.onclick) this.onclick(); }
  }
  const getEl = (sel) => {
    if (!nodes.has(sel)) {
      const el = new MockEl();
      if (sel === "#mdl" || sel === "#rtf") el.appendChild(new MockEl("span"));
      nodes.set(sel, el);
    }
    return nodes.get(sel);
  };
  const appSandbox = {
    ...env.sandbox,
    document: {
      currentScript: { src: ORIGIN + "sakhiya.js?v=114" },
      querySelector: getEl,
      createElement: (tag) => new MockEl(tag),
      addEventListener() {},
    },
    Event: class Event { constructor(type) { this.type = type; } },
    fetch: async (url) => {
      if (String(url) === "tiers.json") return new MockResponse(JSON.stringify(TIERS_JSON), { status: 200 });
      return env.sandbox.fetch(url);
    },
  };
  appSandbox.window = appSandbox;
  appSandbox.self = appSandbox;
  appSandbox.globalThis = appSandbox;
  vm.createContext(appSandbox);
  vm.runInContext(MODELCACHE_SRC, appSandbox, { filename: "modelcache.js" });
  vm.runInContext(SAKHIYA_SRC, appSandbox, { filename: "sakhiya.js" });
  // Stub Sakhiya.load so getVoice can inspect the cached status before worker init completes
  let statusDuringLoad = null;
  let goLabelDuringLoad = null;
  appSandbox.Sakhiya.load = async (opts) => {
    statusDuringLoad = getEl("#mdl").lastElementChild.textContent;
    goLabelDuringLoad = getEl("#golbl").textContent;
    return { model: opts.model, info: { sampleRate: 24000, loadMs: 10 }, switchModel: async () => ({}) };
  };
  vm.runInContext(APP_SRC + "\n;globalThis.__appExports = { tierForUrl, renderStorage, getVoice, st };", appSandbox, { filename: "app.js" });
  await flushAsync(20);

  const { tierForUrl, renderStorage, getVoice, st } = appSandbox.__appExports;
  for (const t of TIERS) {
    const primaryUrl = `${Sakhiya.resolveModelUrls(ORIGIN, t.id)[0]}model.int8.onnx`;
    const matched = tierForUrl(primaryUrl);
    assert.ok(matched, `tierForUrl returned null for primary URL of ${t.id}`);
    assert.equal(matched.id, t.id, `tierForUrl matched wrong tier for ${t.id}`);
  }

  await renderStorage();
  const storageRows = getEl("#storage").children.map(r => r.innerHTML);
  assert.equal(storageRows.length, TIERS.length, "Expected one storage row per cached tier");
  assert.ok(!storageRows.some(h => h.includes("Other files")), "No model weights should appear under Other files");
  for (const t of TIERS) {
    assert.ok(storageRows.some(h => h.includes(t.label)), `Expected storage row for ${t.label}`);
  }

  // Warm reload getVoice shows "loading from this device…" for HF-cached tier
  st.tier = "sakhiya-laya-en";
  await getVoice();
  assert.ok(statusDuringLoad.includes("loading from this device"), `Expected cached loading status, got: ${statusDuringLoad}`);
  assert.equal(goLabelDuringLoad, "Loading model…");
}

// ---- Test 10: switchModel origin consistency with _init and warm, plus worker HF-to-local fallback ----
{
  const WORKER_SRC = fs.readFileSync(path.join(DOCS, "sakhiya-worker.js"), "utf-8");

  // 10a: Verify Voice._init, Voice.switchModel, and Sakhiya.warm all target the same HF origin
  const workerMsgs = [];
  class RecordingWorker {
    postMessage(msg) {
      workerMsgs.push(msg);
      if (msg.type === "init" || msg.type === "switchModel") {
        queueMicrotask(() => this.onmessage({ data: { id: msg.id, type: "ready", info: { sampleRate: 24000 } } }));
      }
    }
    terminate() {}
  }
  const sdkEnv = vm.createContext({
    Worker: RecordingWorker,
    URL,
    Blob,
    console,
    performance: { now: () => 0 },
    document: { currentScript: { src: ORIGIN + "sakhiya.js?v=114" } },
    location: new URL(ORIGIN),
    setTimeout: (fn) => { fn(); return 1; },
  });
  sdkEnv.window = sdkEnv;
  vm.runInContext(SAKHIYA_SRC, sdkEnv, { filename: "sakhiya.js" });

  const voice = await sdkEnv.Sakhiya.load({ model: "sakhiya-laya-en", base: ORIGIN });
  await voice.switchModel({ model: "sakhiya-2-lite" });
  const initMsg = workerMsgs.find(m => m.type === "init");
  const switchMsg = workerMsgs.find(m => m.type === "switchModel");
  assert.equal(initMsg.modelUrl, "https://huggingface.co/NikitHamal/sakhiya-laya-en/resolve/main/");
  assert.equal(initMsg.fallbackModelUrl, `${ORIGIN}models/sakhiya-laya-en/`);
  assert.equal(switchMsg.modelUrl, "https://huggingface.co/NikitHamal/sakhiya-2-lite/resolve/main/");
  assert.equal(switchMsg.fallbackModelUrl, `${ORIGIN}models/micro-am2/`);
  voice.dispose();

  // 10b: Verify sakhiya-worker.js loadModel falls back to local models/<folder>/ when HF returns 503 or network error
  for (const mode of ["config-503", "weight-503"]) {
    const posted = [];
    const fetchedUrls = [];
    const workerEnv = vm.createContext({
      console: { warn() {}, log() {}, error() {} },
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
      location: new URL(ORIGIN),
      Response: MockResponse,
      caches: createMockCaches(),
      ort: {
        env: { wasm: { wasmPaths: "", numThreads: 1 } },
        InferenceSession: { async create() { return { inputNames: ["ids", "dur_mult"], release: async () => {} }; } },
      },
      SakhiyaGGUF: {
        async preload() { return {}; },
        async createSession() { return { _isGGUF: true, inputNames: ["ids", "dur_mult"], dispose() {} }; },
      },
      SK: {
        async load() {},
        expand: (t) => t,
        normalizeAsync: async (t) => t,
      },
      importScripts() {},
      postMessage(msg) { posted.push(msg); },
      fetch: async (url) => {
        const abs = new URL(url, ORIGIN).href;
        fetchedUrls.push(abs);
        if (abs.startsWith("https://huggingface.co/")) {
          if (mode === "config-503" && abs.endsWith("config.json")) {
            return new MockResponse("Service Unavailable", { status: 503 });
          }
          if (mode === "weight-503" && !abs.endsWith("config.json")) {
            return new MockResponse("Service Unavailable", { status: 503 });
          }
        }
        if (abs.endsWith("config.json")) {
          return new MockResponse(JSON.stringify(V2B_CONFIG), { status: 200, headers: { "content-type": "application/json" } });
        }
        const buf = new ArrayBuffer(1024);
        return new MockResponse(buf, { status: 200, headers: { "content-length": "1024" } });
      },
    });
    workerEnv.self = workerEnv;
    workerEnv.window = workerEnv;
    workerEnv.globalThis = workerEnv;
    vm.runInContext(MODELCACHE_SRC, workerEnv, { filename: "modelcache.js" });
    vm.runInContext(TTS_SRC, workerEnv, { filename: "tts.js" });
    vm.runInContext(WORKER_SRC, workerEnv, { filename: "sakhiya-worker.js" });

    workerEnv.onmessage({
      data: {
        id: 1,
        type: "init",
        base: ORIGIN,
        ort: "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/",
        v: "114",
        modelUrl: HF_V2B_BASE,
        fallbackModelUrl: `${ORIGIN}models/v2b/`,
      },
    });
    await flushAsync(25);
    const readyMsg = posted.find(m => m.type === "ready" && m.id === 1);
    assert.ok(readyMsg, `Expected worker init to succeed via local fallback (${mode}), got: ${JSON.stringify(posted)}`);
    assert.ok(fetchedUrls.some(u => u.startsWith(HF_V2B_BASE)), `Expected primary HF attempt (${mode})`);
    assert.ok(fetchedUrls.some(u => u.startsWith(`${ORIGIN}models/v2b/`)), `Expected local fallback fetch (${mode})`);
  }
}

// ---- Test 11: Config-driven WASM prefetch alignment with worker runtime selection ----
{
  const vMatch = SAKHIYA_SRC.match(/var\s+DEFAULT_V\s*=\s*"([^"]+)"/);
  const assetV = vMatch ? vMatch[1] : "141";
  const wasmUrls = (fetches) => fetches.filter(f => f.abs.includes("/wasm/"));

  // 11a: Laya GGUF under COI with relaxed SIMD -> prefetches only sakhiya_laya_wasm_mt_relaxed.{js,wasm}
  {
    const env = createEnv({ crossOriginIsolated: true, relaxedSimd: true });
    env.sandbox.Sakhiya.warm("sakhiya-laya");
    await env.runIdle();
    const prefetched = wasmUrls(env.fetches);
    assert.deepEqual(
      prefetched.map(f => f.abs),
      [
        `${ORIGIN}wasm/sakhiya_laya_wasm_mt_relaxed.js?v=${assetV}`,
        `${ORIGIN}wasm/sakhiya_laya_wasm_mt_relaxed.wasm?v=${assetV}`,
      ],
      "Laya GGUF warming under COI with relaxed SIMD must prefetch only sakhiya_laya_wasm_mt_relaxed.{js,wasm}"
    );
    for (const rec of prefetched) {
      assert.equal(rec.opts.mode, "cors");
      assert.equal(rec.opts.priority, "low");
    }
    const fetchedBytes = prefetched.reduce((sum, rec) => {
      const name = path.basename(new URL(rec.abs).pathname);
      return sum + fs.statSync(path.join(DOCS, "wasm", name)).size;
    }, 0);
    const mtRelaxedDiskBytes =
      fs.statSync(path.join(DOCS, "wasm", "sakhiya_laya_wasm_mt_relaxed.js")).size +
      fs.statSync(path.join(DOCS, "wasm", "sakhiya_laya_wasm_mt_relaxed.wasm")).size;
    assert.equal(
      fetchedBytes,
      mtRelaxedDiskBytes,
      "Warmed WASM bytes under COI with relaxed SIMD must equal sakhiya_laya_wasm_mt_relaxed.{js,wasm} size"
    );
  }

  // 11a2: Laya GGUF under COI without relaxed SIMD -> prefetches only sakhiya_laya_wasm_mt.{js,wasm}
  {
    const env = createEnv({ crossOriginIsolated: true, relaxedSimd: false });
    env.sandbox.Sakhiya.warm("sakhiya-laya");
    await env.runIdle();
    const prefetched = wasmUrls(env.fetches);
    assert.deepEqual(
      prefetched.map(f => f.abs),
      [
        `${ORIGIN}wasm/sakhiya_laya_wasm_mt.js?v=${assetV}`,
        `${ORIGIN}wasm/sakhiya_laya_wasm_mt.wasm?v=${assetV}`,
      ],
      "Laya GGUF warming under COI without relaxed SIMD must prefetch only sakhiya_laya_wasm_mt.{js,wasm}"
    );
    for (const rec of prefetched) {
      assert.equal(rec.opts.mode, "cors");
      assert.equal(rec.opts.priority, "low");
    }
    const fetchedBytes = prefetched.reduce((sum, rec) => {
      const name = path.basename(new URL(rec.abs).pathname);
      return sum + fs.statSync(path.join(DOCS, "wasm", name)).size;
    }, 0);
    const mtDiskBytes =
      fs.statSync(path.join(DOCS, "wasm", "sakhiya_laya_wasm_mt.js")).size +
      fs.statSync(path.join(DOCS, "wasm", "sakhiya_laya_wasm_mt.wasm")).size;
    assert.equal(
      fetchedBytes,
      mtDiskBytes,
      "Warmed WASM bytes under COI without relaxed SIMD must equal sakhiya_laya_wasm_mt.{js,wasm} size"
    );
  }

  // 11b: Laya GGUF under non-COI with relaxed SIMD -> prefetches only sakhiya_laya_wasm_relaxed.{js,wasm}
  {
    const env = createEnv({ crossOriginIsolated: false, relaxedSimd: true });
    env.sandbox.Sakhiya.warm("sakhiya-laya");
    await env.runIdle();
    assert.deepEqual(
      wasmUrls(env.fetches).map(f => f.abs),
      [
        `${ORIGIN}wasm/sakhiya_laya_wasm_relaxed.js?v=${assetV}`,
        `${ORIGIN}wasm/sakhiya_laya_wasm_relaxed.wasm?v=${assetV}`,
      ],
      "Laya GGUF warming under non-COI with relaxed SIMD must prefetch only sakhiya_laya_wasm_relaxed.{js,wasm}"
    );
  }

  // 11c: Laya GGUF under non-COI without relaxed SIMD -> prefetches only sakhiya_laya_wasm.{js,wasm}
  {
    const env = createEnv({ crossOriginIsolated: false, relaxedSimd: false });
    env.sandbox.Sakhiya.warm("sakhiya-laya");
    await env.runIdle();
    assert.deepEqual(
      wasmUrls(env.fetches).map(f => f.abs),
      [
        `${ORIGIN}wasm/sakhiya_laya_wasm.js?v=${assetV}`,
        `${ORIGIN}wasm/sakhiya_laya_wasm.wasm?v=${assetV}`,
      ],
      "Laya GGUF warming under non-COI without relaxed SIMD must prefetch only sakhiya_laya_wasm.{js,wasm}"
    );
  }

  // 11d: Laya GGUF under COI without SharedArrayBuffer -> falls back to single-threaded Laya binary
  {
    const env = createEnv({ crossOriginIsolated: true, withSharedArrayBuffer: false, relaxedSimd: true });
    env.sandbox.Sakhiya.warm("sakhiya-laya");
    await env.runIdle();
    assert.deepEqual(
      wasmUrls(env.fetches).map(f => f.abs),
      [
        `${ORIGIN}wasm/sakhiya_laya_wasm_relaxed.js?v=${assetV}`,
        `${ORIGIN}wasm/sakhiya_laya_wasm_relaxed.wasm?v=${assetV}`,
      ],
      "Laya GGUF warming without SharedArrayBuffer must fall back to single-threaded Laya WASM"
    );
  }

  // 11e: Voca single_graph warming (even under COI) -> prefetches only sakhiya_voca_wasm.{js,wasm}
  {
    const env = createEnv({ crossOriginIsolated: true, relaxedSimd: true });
    env.sandbox.Sakhiya.warm("v2b");
    await env.runIdle();
    assert.deepEqual(
      wasmUrls(env.fetches).map(f => f.abs),
      [
        `${ORIGIN}wasm/sakhiya_voca_wasm.js?v=${assetV}`,
        `${ORIGIN}wasm/sakhiya_voca_wasm.wasm?v=${assetV}`,
      ],
      "Voca single_graph warming must prefetch only sakhiya_voca_wasm.{js,wasm}"
    );
  }

  // 11f: ONNX-only configs (Laya without gguf_file, studio_flow, legacy encoder/decoder ONNX) -> 0 WASM prefetch
  for (const [label, cfg] of [
    ["laya-onnx", { ...LAYA_CONFIG, gguf_file: undefined }],
    ["studio-flow", { studio_flow: true, model_rev: "sf1" }],
    ["legacy-onnx", { sample_rate: 24000 }],
  ]) {
    const env = createEnv({
      crossOriginIsolated: true,
      relaxedSimd: true,
      configs: { "sakhiya-laya": cfg },
    });
    env.sandbox.Sakhiya.warm("sakhiya-laya");
    await env.runIdle();
    assert.deepEqual(
      wasmUrls(env.fetches),
      [],
      `ONNX-only config (${label}) must not prefetch any WASM binaries`
    );
  }

  // 11g: Four-cell warmup-to-worker parity across all (crossOriginIsolated, relaxedSimd) combinations
  for (const crossOriginIsolated of [true, false]) {
    for (const relaxedSimd of [true, false]) {
      const env = createEnv({ crossOriginIsolated, relaxedSimd });
      env.sandbox.Sakhiya.warm("sakhiya-laya");
      await env.runIdle();
      const warmedUrls = wasmUrls(env.fetches).map(f => f.abs);

      const workerRequested = [];
      const workerSandbox = {
        console,
        URL,
        Promise,
        Uint8Array,
        Int32Array,
        Float32Array,
        SharedArrayBuffer,
        Atomics,
        crossOriginIsolated,
        WebAssembly: { validate: () => relaxedSimd },
        location: { href: `${ORIGIN}sakhiya-worker.js` },
        navigator: { hardwareConcurrency: 4 },
        importScripts(scriptUrl) {
          const urlStr = String(scriptUrl);
          workerRequested.push(urlStr);
          const stem = path.basename(new URL(urlStr).pathname, ".js");
          workerSandbox.SakhiyaLayaWasm = async (opts) => {
            workerRequested.push(opts.locateFile(`${stem}.wasm`));
            return { _stub: true };
          };
        },
      };
      workerSandbox.self = workerSandbox;
      workerSandbox.globalThis = workerSandbox;
      vm.createContext(workerSandbox);
      vm.runInContext(GGUF_SESSION_SRC, workerSandbox, { filename: "gguf_session.js" });

      await workerSandbox.SakhiyaGGUF.getLayaModule(`${ORIGIN}wasm/`, assetV);

      assert.deepEqual(
        warmedUrls,
        workerRequested,
        `Sakhiya.warm("sakhiya-laya") must prefetch the exact bundle requested by getLayaModule ` +
        `for crossOriginIsolated=${crossOriginIsolated}, relaxedSimd=${relaxedSimd}`
      );
    }
  }
}

await flushAsync();
assert.equal(unhandled.length, 0, `Unexpected unhandled rejections: ${unhandled.map(String).join("; ")}`);

console.log("PASS: config-driven Cache Storage warming regression tests succeeded.");
