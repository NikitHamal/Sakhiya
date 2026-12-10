#!/usr/bin/env node
/**
 * Regression tests for v6_pro transliteration migration:
 *   1. Byte audit of docs/translit/ (10 files, zero legacy ensemble files).
 *   2. First-load caching of all 9 data files with ?r=<rev> and eviction of pre-seeded legacy entries.
 *   3. Revision bump (translit_rev increment) fetches updated ?r= files and evicts prior ?r= entries.
 *   4. MC.remove(pathname) deletes ?r= versioned cache entries.
 *   5. renderStorage() groups /translit/ under "Romanized Nepali input" with exact byte totals and
 *      removes all /translit/ entries on delete button click.
 *   6. Fallback to g2p.js when onnxruntime-web or asset loading fails.
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DOCS = path.resolve(__dirname, "..", "docs");
const TRANSLIT_DIR = path.join(DOCS, "translit");

const MODELCACHE_SRC = fs.readFileSync(path.join(DOCS, "modelcache.js"), "utf-8");
const ROMAN_SRC = fs.readFileSync(path.join(DOCS, "roman.js"), "utf-8");
const APP_SRC = fs.readFileSync(path.join(DOCS, "app.js"), "utf-8");

const EXPECTED_FILES = {
  "v6_pro/encoder.int8.onnx": 4136645,
  "v6_pro/decoder.int8.onnx": 1993173,
  "v6_pro/vocab.json": 732,
  "ctx.int8.onnx": 3573099,
  "ctx_vocab.txt": 701750,
  "lex_ne.tsv": 4057945,
  "lex_hi.tsv": 55,
  "direct_ne.tsv": 16715,
  "tlm.js": 66766,
};

// ---- Test 1: Byte & structure audit of docs/translit/ ----
{
  const found = [];
  function walk(dir, rel = "") {
    for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
      const p = path.join(dir, ent.name);
      const r = rel ? `${rel}/${ent.name}` : ent.name;
      if (ent.isDirectory()) walk(p, r);
      else found.push({ rel: r, size: fs.statSync(p).size });
    }
  }
  walk(TRANSLIT_DIR);
  assert.equal(found.length, 10, `Expected 10 files in docs/translit/, found ${found.length}: ${found.map(f => f.rel).join(", ")}`);
  const byRel = new Map(found.map(f => [f.rel, f.size]));
  for (const forbidden of ["m2", "a4kd", "subword_lm.tsv", "encoder.int8.onnx", "decoder.int8.onnx", "vocab.json", "config.json"]) {
    assert.ok(!fs.existsSync(path.join(TRANSLIT_DIR, forbidden)), `Forbidden legacy asset still present: ${forbidden}`);
  }
  for (const [rel, size] of Object.entries(EXPECTED_FILES)) {
    assert.equal(byRel.get(rel), size, `Unexpected byte size for ${rel}`);
  }
  const cfg = JSON.parse(fs.readFileSync(path.join(TRANSLIT_DIR, "v6_pro", "config.json"), "utf-8"));
  assert.equal(cfg.hybrid.beam_thr, -0.4);
  assert.equal(cfg.hybrid.oov_conf, 1.5);
  assert.equal(cfg.ctx, true);
  assert.ok(typeof cfg.translit_rev === "string" && cfg.translit_rev.length > 0, "Expected non-empty translit_rev in v6_pro/config.json");
}

const ORIGIN = "https://sakhiya.test/app/";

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
    if (this._body instanceof ArrayBuffer || ArrayBuffer.isView(this._body)) {
      return JSON.parse(new TextDecoder().decode(this._body));
    }
    return structuredClone(this._body);
  }
  async text() {
    if (typeof this._body === "string") return this._body;
    return new TextDecoder().decode(this._body);
  }
  async arrayBuffer() {
    if (this._body instanceof ArrayBuffer) return this._body.slice(0);
    if (ArrayBuffer.isView(this._body)) {
      return this._body.buffer.slice(this._body.byteOffset, this._body.byteOffset + this._body.byteLength);
    }
    return new TextEncoder().encode(String(this._body)).buffer;
  }
  clone() {
    return new MockResponse(this._body, {
      status: this.status,
      headers: Object.fromEntries(this.headers._map.entries()),
    });
  }
}

function createMockCaches() {
  const buckets = new Map();
  function normKey(urlOrReq) {
    const raw = typeof urlOrReq === "string" ? urlOrReq : urlOrReq.url;
    return new URL(raw, ORIGIN).href;
  }
  return {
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
          store.set(normKey(req), res.clone());
        },
        async keys() {
          return [...store.keys()].map(url => ({ url }));
        },
        async delete(req, opts = {}) {
          if (opts && opts.ignoreSearch) {
            const targetPath = new URL(normKey(req)).pathname;
            let deleted = false;
            for (const key of [...store.keys()]) {
              if (new URL(key).pathname === targetPath) {
                store.delete(key);
                deleted = true;
              }
            }
            return deleted;
          }
          return store.delete(normKey(req));
        },
      };
    },
    async delete(name) { return buckets.delete(name); },
  };
}

function createRomanEnv({ cachesApi, rev = "v6_pro-1", withOrt = true, failAssets = false } = {}) {
  const fetches = [];
  const loadedNames = [];

  async function mockFetch(url, opts = {}) {
    const abs = new URL(url, ORIGIN).href;
    fetches.push({ url, abs, opts: { ...opts } });
    if (failAssets) return new MockResponse("err", { status: 500 });
    const parsed = new URL(abs);
    if (parsed.pathname.endsWith("/translit/v6_pro/config.json")) {
      const body = JSON.stringify({ ctx: true, translit_rev: rev });
      return new MockResponse(body, { status: 200, headers: { "content-type": "application/json", "content-length": String(body.length) } });
    }
    if (parsed.pathname.endsWith(".onnx")) {
      const buf = new Uint8Array(128).buffer;
      return new MockResponse(buf, { status: 200, headers: { "content-type": "application/octet-stream", "content-length": "128" } });
    }
    const text = "stub\t1\n";
    return new MockResponse(text, { status: 200, headers: { "content-type": "text/plain", "content-length": String(text.length) } });
  }

  const SK = {
    expand: t => t,
    normalize: t => `FALLBACK:${t}`,
    strong: () => null,
  };

  // Replace dynamic import() of tlm.js with a stub Transliterator that invokes loader() for all 9 pro files.
  const instrumentedRoman = ROMAN_SRC.replace(
    /const \{ Transliterator \} = await import\(.*\);/,
    "const { Transliterator } = globalThis.__MOCK_TLM__;"
  );

  const sandbox = {
    console,
    URL,
    Promise,
    Map,
    Set,
    Uint8Array,
    ArrayBuffer,
    TextDecoder,
    TextEncoder,
    encodeURIComponent,
    location: { origin: new URL(ORIGIN).origin, href: ORIGIN },
    navigator: { storage: { persist: async () => true, persisted: async () => true } },
    Response: MockResponse,
    fetch: mockFetch,
    caches: cachesApi,
    ort: withOrt ? { InferenceSession: { create: async () => ({}) } } : undefined,
    SK,
    __MOCK_TLM__: {
      Transliterator: {
        async create({ loader }) {
          const required = [
            "encoder.int8.onnx",
            "decoder.int8.onnx",
            "vocab.json",
            "config.json",
            "lex_ne.tsv",
            "lex_hi.tsv",
            "direct_ne.tsv",
            "ctx.int8.onnx",
            "ctx_vocab.txt",
          ];
          for (const n of required) {
            loadedNames.push(n);
            await loader(n);
          }
          return {
            async transliterate(text, opts) {
              assert.equal(opts.lang, "ne");
              return `TLM:${text}`;
            },
          };
        },
      },
    },
  };
  sandbox.window = sandbox;
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(MODELCACHE_SRC, sandbox, { filename: "modelcache.js" });
  vm.runInContext(instrumentedRoman, sandbox, { filename: "roman.js" });
  return { sandbox, fetches, loadedNames };
}

// ---- Test 2 & 3: First load caches 9 ?r= files, evicts legacy entries, and revision bump evicts old ?r= ----
{
  const cachesApi = createMockCaches();
  const c = await cachesApi.open("sakhiya-models-v2");
  // Pre-seed legacy ensemble entries + an unrelated TTS model entry
  const legacyPaths = [
    "translit/encoder.int8.onnx",
    "translit/decoder.int8.onnx",
    "translit/vocab.json",
    "translit/config.json",
    "translit/m2/encoder.int8.onnx",
    "translit/a4kd/decoder.int8.onnx",
    "translit/subword_lm.tsv",
    "translit/ctx.int8.onnx",
    "models/v3/model.int8.onnx?r=clean10k",
  ];
  for (const p of legacyPaths) {
    await c.put(ORIGIN + p, new MockResponse(new Uint8Array(64).buffer, { headers: { "content-length": "64" } }));
  }

  const env1 = createRomanEnv({ cachesApi, rev: "v6_pro-1" });
  const out1 = await env1.sandbox.SK.normalizeAsync("namaste", "ne");
  assert.equal(out1, "FALLBACK:TLM:namaste");
  assert.equal(env1.sandbox.SK.romanState(), "ready");

  // Uncached config fetch happened with cache: "no-cache"
  const revFetch = env1.fetches.find(f => f.abs === ORIGIN + "translit/v6_pro/config.json" && f.opts.cache === "no-cache");
  assert.ok(revFetch, "Expected uncached fetch of translit/v6_pro/config.json");

  const keys1 = [...cachesApi._buckets.get("sakhiya-models-v2").keys()].sort();
  const expectedRev1 = [
    ORIGIN + "models/v3/model.int8.onnx?r=clean10k",
    ORIGIN + "translit/ctx.int8.onnx?r=v6_pro-1",
    ORIGIN + "translit/ctx_vocab.txt?r=v6_pro-1",
    ORIGIN + "translit/direct_ne.tsv?r=v6_pro-1",
    ORIGIN + "translit/lex_hi.tsv?r=v6_pro-1",
    ORIGIN + "translit/lex_ne.tsv?r=v6_pro-1",
    ORIGIN + "translit/v6_pro/config.json?r=v6_pro-1",
    ORIGIN + "translit/v6_pro/decoder.int8.onnx?r=v6_pro-1",
    ORIGIN + "translit/v6_pro/encoder.int8.onnx?r=v6_pro-1",
    ORIGIN + "translit/v6_pro/vocab.json?r=v6_pro-1",
  ].sort();
  assert.deepEqual(keys1, expectedRev1, "Expected all 9 ?r=v6_pro-1 files cached, legacy entries pruned, and TTS model untouched");

  // Returning visit with same rev -> 0 cached asset fetches (only 1 uncached config check)
  const env2 = createRomanEnv({ cachesApi, rev: "v6_pro-1" });
  await env2.sandbox.SK.normalizeAsync("namaste", "ne");
  assert.equal(env2.fetches.length, 1, "Returning visit with same rev should only fetch uncached config.json");

  // Revision bump -> fetches new ?r=v6_pro-2 files and deletes all ?r=v6_pro-1 entries
  const env3 = createRomanEnv({ cachesApi, rev: "v6_pro-2" });
  await env3.sandbox.SK.normalizeAsync("namaste", "ne");
  const keys3 = [...cachesApi._buckets.get("sakhiya-models-v2").keys()].sort();
  const expectedRev2 = expectedRev1.map(k => k.replace("?r=v6_pro-1", "?r=v6_pro-2")).sort();
  assert.deepEqual(keys3, expectedRev2, "Revision bump must replace all ?r=v6_pro-1 entries with ?r=v6_pro-2");

  // ---- Test 4: MC.remove(pathname) deletes ?r= versioned entry ----
  await env3.sandbox.MC.remove("/app/translit/v6_pro/encoder.int8.onnx");
  const afterRemove = [...cachesApi._buckets.get("sakhiya-models-v2").keys()];
  assert.ok(!afterRemove.some(k => k.includes("v6_pro/encoder.int8.onnx")), "MC.remove(pathname) must delete ?r= versioned entry");
}

// ---- Test 5: renderStorage() groups /translit/ under "Romanized Nepali input" and deletes all on click ----
{
  const cachesApi = createMockCaches();
  const c = await cachesApi.open("sakhiya-models-v2");
  await c.put(ORIGIN + "models/v3/model.int8.onnx?r=clean10k", new MockResponse(new Uint8Array(1000).buffer, { headers: { "content-length": "1000" } }));
  await c.put(ORIGIN + "translit/v6_pro/encoder.int8.onnx?r=v6_pro-1", new MockResponse(new Uint8Array(4136645).buffer, { headers: { "content-length": "4136645" } }));
  await c.put(ORIGIN + "translit/ctx.int8.onnx?r=v6_pro-1", new MockResponse(new Uint8Array(3573099).buffer, { headers: { "content-length": "3573099" } }));
  await c.put(ORIGIN + "misc/extra.bin", new MockResponse(new Uint8Array(500).buffer, { headers: { "content-length": "500" } }));

  const rows = [];
  const storageEl = {
    innerHTML: "",
    appendChild(node) { rows.push(node); },
  };
  const totalEl = { textContent: "" };

  const sandbox = {
    console,
    URL,
    Promise,
    Map,
    Set,
    Uint8Array,
    ArrayBuffer,
    location: { origin: new URL(ORIGIN).origin, href: ORIGIN },
    navigator: { storage: { persist: async () => true, persisted: async () => true } },
    Response: MockResponse,
    caches: cachesApi,
    document: {
      querySelector(sel) {
        if (sel === "#storage") return storageEl;
        if (sel === "#storageTotal") return totalEl;
        return null;
      },
      querySelectorAll() { return []; },
      createElement(tag) {
        const btn = { onclick: null };
        return {
          tag,
          className: "",
          innerHTML: "",
          querySelector(s) { return s === "button" ? btn : null; },
          _btn: btn,
        };
      },
    },
  };
  sandbox.window = sandbox;
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(MODELCACHE_SRC, sandbox, { filename: "modelcache.js" });

  // Extract only the storage grouping section from app.js without running init()
  const storageSection = APP_SRC
    .replace("init();", "")
    .replace("let TIERS = []", 'let TIERS = [{ id: "v3", label: "Sakhiya v3", dir: "models/v3/" }]');
  vm.runInContext(storageSection, sandbox, { filename: "app.js" });

  await sandbox.renderStorage();
  assert.equal(rows.length, 3, `Expected 3 storage rows (v3, translit, other), got ${rows.length}`);
  const translitRow = rows.find(r => r.innerHTML.includes("Romanized Nepali input"));
  assert.ok(translitRow, "Expected dedicated 'Romanized Nepali input' row in storage panel");
  assert.ok(translitRow.innerHTML.includes("7.4 MB"), `Expected exact byte size (7.4 MB for 7,709,744 B), got: ${translitRow.innerHTML}`);
  assert.ok(rows.some(r => r.innerHTML.includes("Sakhiya v3")), "Expected TTS tier row");
  assert.ok(rows.some(r => r.innerHTML.includes("Other files")), "Expected Other files row for misc/extra.bin");

  // Click delete on Romanized Nepali input row
  rows.length = 0;
  await translitRow._btn.onclick();
  const remaining = [...cachesApi._buckets.get("sakhiya-models-v2").keys()].sort();
  assert.deepEqual(remaining, [
    ORIGIN + "misc/extra.bin",
    ORIGIN + "models/v3/model.int8.onnx?r=clean10k",
  ], "Clicking delete on Romanized Nepali input must remove all /translit/ entries and keep others");
}

// ---- Test 6: Blob Web Worker origin (location.href = "blob:...") still prunes legacy entries ----
{
  const cachesApi = createMockCaches();
  const c = await cachesApi.open("sakhiya-models-v2");
  await c.put(ORIGIN + "translit/m2/encoder.int8.onnx", new MockResponse(new Uint8Array(64).buffer, { headers: { "content-length": "64" } }));
  await c.put(ORIGIN + "translit/subword_lm.tsv", new MockResponse(new Uint8Array(64).buffer, { headers: { "content-length": "64" } }));

  const envBlob = createRomanEnv({ cachesApi, rev: "v6_pro-1" });
  envBlob.sandbox.SAKHIYA_BASE = ORIGIN;
  envBlob.sandbox.location = { origin: "null", href: "blob:" + ORIGIN + "fake-worker-uuid" };
  await envBlob.sandbox.SK.normalizeAsync("namaste", "ne");

  const keysBlob = [...cachesApi._buckets.get("sakhiya-models-v2").keys()];
  assert.equal(keysBlob.length, 9, `Blob worker must prune legacy entries and keep 9 v6_pro files, got ${keysBlob.length}`);
  assert.ok(!keysBlob.some(k => k.includes("/m2/") || k.includes("subword_lm.tsv")), "Blob worker must prune legacy ensemble entries");
}

// ---- Test 7: Fallback to g2p.js when ort or asset loading fails ----
{
  const cachesApi = createMockCaches();
  const envNoOrt = createRomanEnv({ cachesApi, withOrt: false });
  const outNoOrt = await envNoOrt.sandbox.SK.normalizeAsync("namaste", "ne");
  assert.equal(outNoOrt, "FALLBACK:namaste");
  assert.equal(envNoOrt.sandbox.SK.romanState(), "fallback");

  const envFail = createRomanEnv({ cachesApi, withOrt: true, failAssets: true });
  const outFail = await envFail.sandbox.SK.normalizeAsync("namaste", "ne");
  assert.equal(outFail, "FALLBACK:namaste");
  assert.equal(envFail.sandbox.SK.romanState(), "fallback");
}

console.log("PASS: v6_pro transliteration cache, eviction, storage UI, and fallback tests succeeded.");
