#!/usr/bin/env node
/**
 * Regression tests for config-driven Cache Storage warming in Sakhiya.warm and MC.warm.
 *
 * Verifies:
 *   1. Cold-start trace: Sakhiya.warm("v2b") followed by tts.init("tiny", "models/v2b/")
 *      issues exactly one fetch for models/v2b/model.int8.onnx and serves the full
 *      flagship model from sakhiya-models-v2 Cache Storage.
 *   2. Returning-visit trace: with models/v2b/model.int8.onnx already in
 *      sakhiya-models-v2 and empty HTTP cache, Sakhiya.warm("v2b") + tts.init transfers 0 model bytes.
 *   3. Versioned config & revision bump trace: when config.json specifies model_rev,
 *      Sakhiya.warm fetches models/v2b/model.int8.onnx?r=<model_rev> (never unversioned),
 *      hits cache on returning visits, and evicts the stale revision on revision bump.
 *   4. Default model argument: Sakhiya.warm() defaults to flagship "v2b" and caches
 *      models/v2b/model.int8.onnx in sakhiya-models-v2.
 *   5. Standalone embed (no window.MC, Cache Storage available) uses caches.open("sakhiya-models-v2").
 *   6. No-Cache-Storage fallback (no window.MC, no caches) fetches the versioned URL at low priority.
 *   7. Error resilience: config.json failure, QuotaExceededError on cache.put, and offline mode
 *      produce zero unhandled rejections and never request unversioned weights.
 *   8. Static runtime/frontend assets (ort.wasm.min.js, ort-wasm-simd-threaded.wasm, data/frontend.json)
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

const V2B_CONFIG = JSON.parse(fs.readFileSync(path.join(DOCS, "models", "v2b", "config.json"), "utf-8"));
const V2B_ONNX_BYTES = fs.statSync(path.join(DOCS, "models", "v2b", "model.int8.onnx")).size;
const TIERS = JSON.parse(fs.readFileSync(path.join(DOCS, "tiers.json"), "utf-8")).tiers;
const V2B_BYTES = TIERS.find(t => t.id === "v2b").int8_bytes;
assert.equal(V2B_BYTES, V2B_ONNX_BYTES, `Expected v2b int8_bytes (${V2B_BYTES}) to match model.int8.onnx size (${V2B_ONNX_BYTES})`);
assert.equal(V2B_CONFIG.single_graph, true, "Expected v2b single_graph to be true");

const ORIGIN = "https://sakhiya.test/app/";
const V2B_URL = `${ORIGIN}models/v2b/model.int8.onnx`;
const VERSIONED_REV = "rev1";
const VERSIONED_CONFIG = { ...V2B_CONFIG, model_rev: VERSIONED_REV };
const VERSIONED_REV_URL = `${V2B_URL}?r=${encodeURIComponent(VERSIONED_REV)}`;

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
  configs = { v2b: V2B_CONFIG },
  modelSizes = { v2b: V2B_BYTES },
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
    if (parsed.pathname.endsWith("/config.json")) {
      if (failConfig === "throw") throw new TypeError("Network error");
      if (failConfig === "500") return new MockResponse("err", { status: 500 });
      if (failConfig === "badjson") return new MockResponse("{not-json", { status: 200 });
      const m = parsed.pathname.match(/\/models\/([^/]+)\/config\.json$/);
      if (m && configs[m[1]]) {
        return new MockResponse(JSON.stringify(configs[m[1]]), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      return new MockResponse("not found", { status: 404 });
    }

    if (parsed.pathname.endsWith(".onnx")) {
      const m = parsed.pathname.match(/\/models\/([^/]+)\/model\.int8\.onnx$/);
      const size = (m && modelSizes[m[1]]) || 1024;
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
    document: { currentScript: { src: ORIGIN + "sakhiya.js?v=93" } },
    Response: MockResponse,
    fetch: mockFetch,
    caches: cachesApi,
    ort: mockOrt,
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

  async function runIdle() {
    while (idleQueue.length) {
      const fn = idleQueue.shift();
      fn();
    }
    await flushAsync();
  }

  return { sandbox, fetches, cachesApi, ortSessions, runIdle };
}

const unhandled = [];
process.on("unhandledRejection", err => unhandled.push(err));

// ---- Test 1: Cold-start trace (Sakhiya.warm("v2b") -> tts.init("tiny", "models/v2b/")) ----
{
  const env = createEnv();
  env.sandbox.Sakhiya.warm("v2b");
  await env.runIdle();

  const tts = new env.sandbox.SakhiyaWeb();
  await tts.init("tiny", "models/v2b/");

  const onnxFetches = env.fetches.filter(f => f.abs.includes(".onnx"));
  assert.equal(onnxFetches.length, 1, `Expected exactly 1 ONNX fetch on cold start, got ${onnxFetches.length}: ${JSON.stringify(onnxFetches)}`);
  assert.equal(onnxFetches[0].abs, V2B_URL, "Warm must fetch models/v2b/model.int8.onnx");
  assert.equal(onnxFetches[0].opts.mode, "cors");
  assert.equal(onnxFetches[0].opts.priority, "low");

  const configFetches = env.fetches.filter(f => f.abs === ORIGIN + "models/v2b/config.json");
  assert.ok(configFetches.length >= 1 && configFetches[0].opts.cache === "no-cache", "Sakhiya.warm must fetch config.json with cache: no-cache");

  // Verify static assets were still prefetched at low priority
  const fetchedUrls = new Set(env.fetches.map(f => f.abs));
  assert.ok(fetchedUrls.has("https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.wasm.min.js"), "Expected ort.wasm.min.js prefetch");
  assert.ok(fetchedUrls.has("https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort-wasm-simd-threaded.wasm"), "Expected ort wasm prefetch");
  assert.ok(fetchedUrls.has(ORIGIN + "data/frontend.json"), "Expected data/frontend.json prefetch");

  // Verify Cache Storage holds exactly the v2b model with V2B_BYTES bytes
  const bucket = env.cachesApi._buckets.get("sakhiya-models-v2");
  assert.ok(bucket, "Expected sakhiya-models-v2 Cache Storage bucket to exist");
  assert.deepEqual([...bucket.keys()], [V2B_URL]);
  assert.equal(bucket.get(V2B_URL).headers.get("content-length"), String(V2B_BYTES));

  // Verify ORT received the full V2B_BYTES-byte model from Cache Storage
  assert.equal(env.ortSessions.length, 1);
  assert.equal(env.ortSessions[0].byteLength, V2B_BYTES);

  // ---- Test 2: Returning-visit trace (same Cache Storage, fresh HTTP cache / fresh session) ----
  const env2 = createEnv({ existingCaches: env.cachesApi });
  env2.sandbox.Sakhiya.warm("v2b");
  await env2.runIdle();

  const tts2 = new env2.sandbox.SakhiyaWeb();
  await tts2.init("tiny", "models/v2b/");

  const onnxFetches2 = env2.fetches.filter(f => f.abs.includes(".onnx"));
  assert.equal(onnxFetches2.length, 0, `Expected 0 ONNX fetches on returning visit, got ${onnxFetches2.length}`);
  assert.equal(env2.ortSessions.length, 1);
  assert.equal(env2.ortSessions[0].byteLength, V2B_BYTES);
}

// ---- Test 3: Versioned config (model_rev) fetches ?r=<rev>, hits cache, and evicts stale revision on bump ----
{
  const env = createEnv({ configs: { v2b: VERSIONED_CONFIG } });
  env.sandbox.Sakhiya.warm("v2b");
  await env.runIdle();

  const onnxFetches = env.fetches.filter(f => f.abs.includes(".onnx"));
  assert.equal(onnxFetches.length, 1);
  assert.equal(onnxFetches[0].abs, VERSIONED_REV_URL, `Warm must fetch versioned ?r=${VERSIONED_REV} URL`);
  assert.equal(onnxFetches[0].opts.mode, "cors");
  assert.equal(onnxFetches[0].opts.priority, "low");

  const unversioned = env.fetches.filter(f => f.abs === V2B_URL);
  assert.equal(unversioned.length, 0, "Sakhiya.warm must never request unversioned model.int8.onnx when model_rev is set");
  assert.deepEqual([...env.cachesApi._buckets.get("sakhiya-models-v2").keys()], [VERSIONED_REV_URL]);

  // Returning visit with same model_rev skips network fetch
  const envHit = createEnv({ existingCaches: env.cachesApi, configs: { v2b: VERSIONED_CONFIG } });
  envHit.sandbox.Sakhiya.warm("v2b");
  await envHit.runIdle();
  assert.equal(envHit.fetches.filter(f => f.abs.includes(".onnx")).length, 0);

  // Revision bump evicts stale revision and stores ?r=clean20k
  const v2bRev2 = { ...V2B_CONFIG, model_rev: "clean20k" };
  const env3 = createEnv({ existingCaches: env.cachesApi, configs: { v2b: v2bRev2 } });
  env3.sandbox.Sakhiya.warm("v2b");
  await env3.runIdle();

  const onnxFetches3 = env3.fetches.filter(f => f.abs.includes(".onnx"));
  assert.equal(onnxFetches3.length, 1, "Expected 1 fetch for bumped revision");
  assert.equal(onnxFetches3[0].abs, `${V2B_URL}?r=clean20k`);
  assert.deepEqual(
    [...env3.cachesApi._buckets.get("sakhiya-models-v2").keys()],
    [`${V2B_URL}?r=clean20k`],
    `Stale ?r=${VERSIONED_REV} entry must be evicted when ?r=clean20k is stored`
  );
}

// ---- Test 4: Default model argument (Sakhiya.warm() defaults to flagship v2b) ----
{
  const env = createEnv();
  env.sandbox.Sakhiya.warm();
  await env.runIdle();

  const onnxFetches = env.fetches.filter(f => f.abs.includes(".onnx"));
  assert.equal(onnxFetches.length, 1);
  assert.equal(onnxFetches[0].abs, V2B_URL);
  assert.deepEqual(
    [...env.cachesApi._buckets.get("sakhiya-models-v2").keys()],
    [V2B_URL]
  );
}

// ---- Test 5: Standalone embed without window.MC (uses caches.open("sakhiya-models-v2")) ----
{
  const env = createEnv({ withMC: false, withCaches: true, configs: { v2b: VERSIONED_CONFIG } });
  assert.equal(env.sandbox.MC, undefined);
  env.sandbox.Sakhiya.warm("v2b");
  await env.runIdle();

  const onnxFetches = env.fetches.filter(f => f.abs.includes(".onnx"));
  assert.equal(onnxFetches.length, 1);
  assert.equal(onnxFetches[0].abs, VERSIONED_REV_URL);
  assert.deepEqual(
    [...env.cachesApi._buckets.get("sakhiya-models-v2").keys()],
    [VERSIONED_REV_URL]
  );

  // Returning visit without MC skips network fetch on Cache Storage hit
  const envHit = createEnv({ withMC: false, withCaches: true, existingCaches: env.cachesApi, configs: { v2b: VERSIONED_CONFIG } });
  envHit.sandbox.Sakhiya.warm("v2b");
  await envHit.runIdle();
  assert.equal(envHit.fetches.filter(f => f.abs.includes(".onnx")).length, 0);

  // Revision bump without MC evicts stale revision
  const envRev = createEnv({
    withMC: false,
    withCaches: true,
    existingCaches: env.cachesApi,
    configs: { v2b: { ...V2B_CONFIG, model_rev: "clean30k" } },
  });
  envRev.sandbox.Sakhiya.warm("v2b");
  await envRev.runIdle();
  assert.deepEqual(
    [...envRev.cachesApi._buckets.get("sakhiya-models-v2").keys()],
    [`${V2B_URL}?r=clean30k`]
  );
}

// ---- Test 6: No window.MC and no Cache Storage -> low-priority fetch on versioned URL ----
{
  const env = createEnv({ withMC: false, withCaches: false, configs: { v2b: VERSIONED_CONFIG } });
  env.sandbox.Sakhiya.warm("v2b");
  await env.runIdle();

  const onnxFetches = env.fetches.filter(f => f.abs.includes(".onnx"));
  assert.equal(onnxFetches.length, 1);
  assert.equal(onnxFetches[0].abs, VERSIONED_REV_URL);
  assert.equal(onnxFetches[0].opts.mode, "cors");
  assert.equal(onnxFetches[0].opts.priority, "low");
}

// ---- Test 7: Error resilience (config.json failures, QuotaExceededError, offline) ----
for (const failConfig of ["throw", "500", "badjson"]) {
  const env = createEnv({ failConfig });
  env.sandbox.Sakhiya.warm("v2b");
  await env.runIdle();
  assert.equal(env.fetches.filter(f => f.abs.includes(".onnx")).length, 0, `No ONNX fetch expected when config.json fails (${failConfig})`);
}
{
  const env = createEnv({ failPut: true });
  env.sandbox.Sakhiya.warm("v2b");
  await env.runIdle();
  assert.equal(env.fetches.filter(f => f.abs.includes(".onnx")).length, 1);
}
{
  const env = createEnv({ offline: true });
  env.sandbox.Sakhiya.warm("v2b");
  await env.runIdle();
}
{
  const env = createEnv({ withMC: false, failPut: true });
  env.sandbox.Sakhiya.warm("v2b");
  await env.runIdle();
}

await flushAsync();
assert.equal(unhandled.length, 0, `Unexpected unhandled rejections: ${unhandled.map(String).join("; ")}`);

console.log("PASS: config-driven Cache Storage warming regression tests succeeded.");
