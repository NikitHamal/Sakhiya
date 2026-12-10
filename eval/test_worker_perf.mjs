#!/usr/bin/env node
/**
 * Regression & benchmark tests for split frontend tables, parallel init,
 * Cache Storage caching, lazy Roman fallback loading, and Web Worker reuse.
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const DOCS = path.join(ROOT, "docs");

function median(arr) {
  const s = arr.slice().sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

// 1. Payload size and JSON.parse benchmark
{
  const corePath = path.join(DOCS, "data", "frontend-core.json");
  const romanPath = path.join(DOCS, "data", "frontend-roman.json");
  const fullPath = path.join(DOCS, "data", "frontend.json");
  const coreRaw = fs.readFileSync(corePath, "utf8");
  const romanRaw = fs.readFileSync(romanPath, "utf8");
  const fullRaw = fs.readFileSync(fullPath, "utf8");
  const coreBytes = Buffer.byteLength(coreRaw, "utf8");
  const fullBytes = Buffer.byteLength(fullRaw, "utf8");

  assert.ok(coreBytes < 10_000, `frontend-core.json too large: ${coreBytes} B`);
  assert.deepEqual(
    { ...JSON.parse(coreRaw), ...JSON.parse(romanRaw) },
    JSON.parse(fullRaw),
    "frontend-core.json + frontend-roman.json must equal frontend.json"
  );

  // Warm up V8
  JSON.parse(coreRaw);
  JSON.parse(fullRaw);

  const coreTimes = [];
  for (let i = 0; i < 25; i++) {
    const t0 = performance.now();
    JSON.parse(coreRaw);
    coreTimes.push(performance.now() - t0);
  }
  const fullTimes = [];
  for (let i = 0; i < 7; i++) {
    const t0 = performance.now();
    JSON.parse(fullRaw);
    fullTimes.push(performance.now() - t0);
  }
  const coreMed = median(coreTimes);
  const fullMed = median(fullTimes);
  assert.ok(coreMed < 2.0, `frontend-core.json median parse too slow: ${coreMed.toFixed(3)} ms`);
  console.log(
    `PASS [benchmark]: core=${coreBytes} B (${coreMed.toFixed(3)} ms median) vs full=${fullBytes} B (${fullMed.toFixed(2)} ms median)`
  );
}

// Helper: in-memory Cache Storage mock
function makeCachesMock() {
  const stores = new Map();
  return {
    stores,
    async open(name) {
      if (!stores.has(name)) stores.set(name, new Map());
      const map = stores.get(name);
      return {
        async match(url) {
          const entry = map.get(String(url));
          if (!entry) return undefined;
          return {
            headers: new Headers(entry.headers),
            async arrayBuffer() { return entry.buf.slice(0); },
            clone() { return { async blob() { return { size: entry.buf.byteLength }; } }; }
          };
        },
        async put(url, res) {
          const buf = await res.arrayBuffer();
          const headers = {};
          res.headers.forEach((v, k) => { headers[k] = v; });
          map.set(String(url), { buf, headers });
        },
        async keys() { return [...map.keys()].map(u => ({ url: u })); },
        async delete(req) { return map.delete(typeof req === "string" ? req : req.url); }
      };
    },
    async delete(name) { return stores.delete(name); }
  };
}

// Helper: create a sandboxed sakhiya-worker.js environment
function createWorkerEnv({ failCore404 = false, cachesMock = makeCachesMock(), deferFetches = false } = {}) {
  const importCalls = [];
  const fetchCalls = [];
  const posted = [];
  const releasedSessions = [];
  const createdSessions = [];
  const pendingFetches = [];

  const ctx = {
    console,
    URL,
    Headers,
    Response,
    TextDecoder,
    Uint8Array,
    Float32Array,
    Int32Array,
    BigInt64Array,
    BigInt,
    Map,
    Set,
    Promise,
    Error,
    Object,
    Array,
    Math,
    Number,
    String,
    JSON,
    RegExp,
    isFinite,
    performance,
    location: { href: "https://example.test/sakhiya/index.html" },
    navigator: { hardwareConcurrency: 2 },
    crossOriginIsolated: false,
    caches: cachesMock,
    postMessage(m) { posted.push(m); },
    importScripts(...args) {
      importCalls.push(args);
      for (const u of args) {
        if (u.endsWith("ort.wasm.min.js")) {
          ctx.ort = {
            env: { wasm: {} },
            Tensor: class Tensor { constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; } },
            InferenceSession: {
              async create(bytes, opts) {
                const sess = {
                  inputNames: ["tokens", "stress", "voice", "speed", "pitch_shift", "pitch_range", "dur_mult", "pitch_add", "energy_add"],
                  released: false,
                  async run() { return { audio: { data: new Float32Array(512) } }; },
                  async release() { this.released = true; releasedSessions.push(this); }
                };
                createdSessions.push(sess);
                return sess;
              }
            }
          };
          continue;
        }
        const rel = u.replace("https://example.test/sakhiya/", "").split("?")[0];
        const code = fs.readFileSync(path.join(DOCS, rel), "utf8");
        vm.runInContext(code, sandbox, { filename: rel });
      }
    },
    fetch(url, opts) {
      const s = String(url);
      fetchCalls.push({ url: s, opts });
      const respond = () => {
        if (failCore404 && s.endsWith("data/frontend-core.json")) {
          return { ok: false, status: 404, headers: new Headers(), async json() { throw new Error("404"); }, async arrayBuffer() { throw new Error("404"); } };
        }
        const rel = s.replace("https://example.test/sakhiya/", "").split("?")[0];
        const full = path.join(DOCS, rel);
        if (!fs.existsSync(full)) {
          return { ok: false, status: 404, headers: new Headers(), async json() { throw new Error("404"); }, async arrayBuffer() { throw new Error("404"); } };
        }
        const buf = fs.readFileSync(full);
        const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
        return {
          ok: true,
          status: 200,
          headers: new Headers({ "content-type": rel.endsWith(".json") ? "application/json" : "application/octet-stream" }),
          async arrayBuffer() { return ab.slice(0); },
          async json() { return JSON.parse(buf.toString("utf8")); },
          async text() { return buf.toString("utf8"); }
        };
      };
      if (deferFetches) {
        return new Promise(resolve => pendingFetches.push(() => resolve(respond())));
      }
      return Promise.resolve(respond());
    }
  };
  ctx.self = ctx;
  ctx.window = ctx;
  const sandbox = vm.createContext(ctx);
  vm.runInContext(fs.readFileSync(path.join(DOCS, "sakhiya-worker.js"), "utf8"), sandbox, { filename: "sakhiya-worker.js" });

  function waitFor(id) {
    return new Promise((resolve, reject) => {
      const check = () => {
        const hit = posted.find(m => m.id === id && m.type !== "status");
        if (hit) {
          if (hit.type === "error") reject(new Error(hit.message));
          else resolve(hit);
        } else {
          setImmediate(check);
        }
      };
      check();
    });
  }

  return { ctx, importCalls, fetchCalls, posted, releasedSessions, createdSessions, pendingFetches, waitFor };
}

// 2. Cold start: single batched importScripts, parallel fetches, zero frontend-roman.json, Cache Storage hit on repeat
{
  const sharedCaches = makeCachesMock();
  const env = createWorkerEnv({ cachesMock: sharedCaches, deferFetches: true });
  env.ctx.onmessage({
    data: {
      type: "init",
      id: 1,
      base: "https://example.test/sakhiya/",
      ort: "https://cdn.test/ort/",
      v: "93",
      modelUrl: "https://example.test/sakhiya/models/femto/"
    }
  });

  // Give microtasks a tick to kick off all parallel fetches before any resolves
  await new Promise(r => setTimeout(r, 20));
  assert.equal(env.importCalls.length, 1, `Expected 1 batched importScripts call, got ${env.importCalls.length}`);
  assert.equal(env.importCalls[0].length, 8, `Expected 8 scripts in batched importScripts, got ${env.importCalls[0].length}`);

  const inFlightUrls = env.fetchCalls.map(c => c.url);
  assert.ok(inFlightUrls.some(u => u.endsWith("data/frontend-core.json")), "frontend-core.json not started in parallel");
  assert.ok(inFlightUrls.some(u => u.endsWith("models/femto/config.json")), "config.json not started in parallel");
  assert.ok(inFlightUrls.some(u => u.endsWith("models/femto/model.int8.onnx")), "model.int8.onnx not started in parallel");
  assert.ok(!inFlightUrls.some(u => u.includes("frontend-roman.json")), "frontend-roman.json must NOT be fetched on Devanagari cold start");
  assert.ok(!env.fetchCalls.some(c => c.opts && c.opts.cache === "no-cache"), "config.json must not use cache: no-cache");

  // Resolve all deferred fetches
  while (env.pendingFetches.length) env.pendingFetches.shift()();
  const readyMsg = await env.waitFor(1);
  assert.equal(readyMsg.type, "ready");

  // Speak Devanagari text — must not fetch frontend-roman.json
  env.ctx.onmessage({ data: { type: "speak", id: 2, group: 1, text: "नमस्ते, आज मौसम राम्रो छ।", opts: { lang: "ne" } } });
  const audioMsg = await env.waitFor(2);
  assert.equal(audioMsg.type, "audio");
  assert.ok(!env.fetchCalls.some(c => c.url.includes("frontend-roman.json")), "Devanagari synthesis must not fetch frontend-roman.json");

  // Verify Cache Storage contains frontend-core.json, config.json, model.int8.onnx
  const cacheMap = sharedCaches.stores.get("sakhiya-models-v1");
  assert.ok(cacheMap, "sakhiya-models-v1 cache should exist");
  const cachedUrls = [...cacheMap.keys()];
  assert.ok(cachedUrls.some(u => u.endsWith("data/frontend-core.json")), "frontend-core.json should be cached");
  assert.ok(cachedUrls.some(u => u.endsWith("models/femto/config.json")), "config.json should be cached");
  assert.ok(cachedUrls.some(u => u.endsWith("models/femto/model.int8.onnx")), "model.int8.onnx should be cached");

  // Repeat visit with warm Cache Storage: zero network fetches
  const env2 = createWorkerEnv({ cachesMock: sharedCaches });
  env2.ctx.onmessage({
    data: {
      type: "init",
      id: 10,
      base: "https://example.test/sakhiya/",
      ort: "https://cdn.test/ort/",
      v: "93",
      modelUrl: "https://example.test/sakhiya/models/femto/"
    }
  });
  const ready2 = await env2.waitFor(10);
  assert.equal(ready2.type, "ready");
  assert.equal(env2.fetchCalls.length, 0, `Repeat visit should make 0 network fetches, got: ${env2.fetchCalls.map(c => c.url)}`);
  console.log("PASS [cold-start & cache-repeat]: batched importScripts, parallel init, 0 roman fetches, 0 repeat network fetches");
}

// 3. Fallback to frontend.json when frontend-core.json returns 404
{
  const env = createWorkerEnv({ failCore404: true });
  env.ctx.onmessage({
    data: {
      type: "init",
      id: 1,
      base: "https://example.test/sakhiya/",
      ort: "https://cdn.test/ort/",
      v: "93",
      modelUrl: "https://example.test/sakhiya/models/nano/"
    }
  });
  const readyMsg = await env.waitFor(1);
  assert.equal(readyMsg.type, "ready");
  assert.ok(env.fetchCalls.some(c => c.url.endsWith("data/frontend.json")), "Should fall back to data/frontend.json on 404");
  console.log("PASS [404-fallback]: gracefully falls back to data/frontend.json");
}

// 4. Worker reuse and session release on switchModel (v3 -> micro-am2 -> nano -> femto)
{
  const env = createWorkerEnv();
  env.ctx.onmessage({
    data: {
      type: "init",
      id: 1,
      base: "https://example.test/sakhiya/",
      ort: "https://cdn.test/ort/",
      v: "93",
      modelUrl: "https://example.test/sakhiya/models/v3/"
    }
  });
  await env.waitFor(1);
  assert.equal(env.importCalls.length, 1);
  const coreFetchesBefore = env.fetchCalls.filter(c => c.url.includes("frontend")).length;

  let nextId = 2;
  for (const tier of ["micro-am2", "nano", "femto"]) {
    const id = nextId++;
    env.ctx.onmessage({
      data: {
        type: "switchModel",
        id,
        cancelGroup: 1,
        modelUrl: `https://example.test/sakhiya/models/${tier}/`
      }
    });
    const res = await env.waitFor(id);
    assert.equal(res.type, "ready");
  }
  assert.equal(env.importCalls.length, 1, "switchModel must NOT re-import runtime scripts");
  assert.equal(env.fetchCalls.filter(c => c.url.includes("frontend")).length, coreFetchesBefore, "switchModel must NOT re-fetch frontend tables");
  assert.equal(env.createdSessions.length, 4, "Should create 4 sessions total (initial + 3 switches)");
  assert.equal(env.releasedSessions.length, 3, "Should release all 3 prior sessions on switch");

  // Also verify app.js no longer calls voice.dispose() in getVoice() and sakhiya.js warms frontend-core.json
  const appSrc = fs.readFileSync(path.join(DOCS, "app.js"), "utf8");
  assert.ok(!appSrc.includes("voice.dispose()"), "app.js must not call voice.dispose() on tier switch");
  assert.ok(appSrc.includes("voice.switchModel("), "app.js must call voice.switchModel()");
  const sdkSrc = fs.readFileSync(path.join(DOCS, "sakhiya.js"), "utf8");
  assert.ok(sdkSrc.includes("Voice.prototype.switchModel"), "sakhiya.js must expose Voice.prototype.switchModel");
  assert.ok(sdkSrc.includes('data/frontend-core.json'), "Sakhiya.warm must warm data/frontend-core.json");
  assert.ok(!sdkSrc.includes('data/frontend.json'), "Sakhiya.warm must not warm data/frontend.json");
  console.log("PASS [worker-reuse]: 3 tier switches reused worker, released 3 sessions, 0 script/table reloads");
}

// 5. Lazy Roman fallback (Nepali fallback & Tharu) produces identical normalized text to full frontend.json
{
  const fullData = JSON.parse(fs.readFileSync(path.join(DOCS, "data", "frontend.json"), "utf8"));
  const coreData = JSON.parse(fs.readFileSync(path.join(DOCS, "data", "frontend-core.json"), "utf8"));
  const romanData = JSON.parse(fs.readFileSync(path.join(DOCS, "data", "frontend-roman.json"), "utf8"));

  async function runNormalize(mode, text, lang) {
    let romanFetches = 0;
    const ctx = {
      console,
      TextDecoder,
      Uint8Array,
      Promise,
      Set,
      Map,
      Object,
      Array,
      Math,
      Number,
      String,
      JSON,
      RegExp,
      fetch: async (u) => {
        if (String(u).includes("frontend-roman.json")) { romanFetches++; return { ok: true, json: async () => structuredClone(romanData) }; }
        if (String(u).includes("frontend-core.json")) return { ok: true, json: async () => structuredClone(coreData) };
        return { ok: true, json: async () => structuredClone(fullData) };
      }
    };
    ctx.window = ctx;
    ctx.self = ctx;
    const sb = vm.createContext(ctx);
    vm.runInContext(fs.readFileSync(path.join(DOCS, "g2p.js"), "utf8"), sb);
    vm.runInContext(fs.readFileSync(path.join(DOCS, "roman.js"), "utf8"), sb);
    await ctx.SK.load(mode === "full" ? "data/frontend.json" : "data/frontend-core.json");
    const out1 = await ctx.SK.normalizeAsync(text, lang);
    const out2 = await ctx.SK.normalizeAsync(text, lang);
    return { out1, out2, romanFetches };
  }

  for (const [text, lang] of [
    ["ma ghar jadai chu", "ne"],
    ["namaste, mero naam sakhiya ho", "ne"],
    ["hamar ghar kailali ba", "thr_dangaura"]
  ]) {
    const ref = await runNormalize("full", text, lang);
    const lazy = await runNormalize("split", text, lang);
    assert.equal(lazy.out1, ref.out1, `Lazy output mismatch for (${lang}) "${text}": ${lazy.out1} !== ${ref.out1}`);
    assert.equal(lazy.out2, ref.out2);
    assert.equal(lazy.romanFetches, 1, `Expected exactly 1 lazy fetch of frontend-roman.json for (${lang}), got ${lazy.romanFetches}`);
  }
  console.log("PASS [lazy-roman]: single lazy fetch and identical normalized Devanagari for Nepali fallback & Tharu");
}

console.log("ALL REGRESSION TESTS PASSED");
