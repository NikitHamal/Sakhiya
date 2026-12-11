#!/usr/bin/env node
/**
 * Contract tests for manifest-derived SDK metadata, default model resolution,
 * worker control detection (v3 champ vs v2b dur_mult), sayLong telemetry/contract,
 * and compare/manifest.json v3 RTF coverage.
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DOCS = path.resolve(__dirname, "..", "docs");

const tiersDoc = JSON.parse(fs.readFileSync(path.join(DOCS, "tiers.json"), "utf-8"));
const manifestV1 = tiersDoc.manifest_v1;
const expectedDefault = tiersDoc.tiers[0].id;
assert.equal(manifestV1.default_model, expectedDefault, `manifest_v1.default_model must match tiers[0].id (${expectedDefault})`);
assert.equal(manifestV1.models.length, tiersDoc.tiers.length, "manifest_v1.models must match tiers length");

// 1. Verify Sakhiya SDK synchronous models, defaultModel, load(), and warm() default to manifest_v1.default_model
{
  const workerMessages = [];
  const warmFetches = [];
  const idleQueue = [];
  const ORIGIN = "https://sakhiya.test/app/";

  class MockWorker {
    constructor(url) {
      this.url = url;
      this.onmessage = null;
      this.onerror = null;
    }
    postMessage(msg) {
      workerMessages.push(msg);
      if (msg.type === "init" && this.onmessage) {
        queueMicrotask(() => {
          this.onmessage({ data: { type: "ready", id: msg.id, info: { sampleRate: 24000, controls: true } } });
        });
      }
    }
    terminate() {}
  }

  const sandbox = {
    console,
    URL: Object.assign(URL, { createObjectURL: () => "blob:mock", revokeObjectURL: () => {} }),
    Blob,
    Promise,
    Math,
    Worker: MockWorker,
    location: { origin: new URL(ORIGIN).origin, href: ORIGIN },
    document: { currentScript: { src: ORIGIN + "sakhiya.js?v=93" } },
    fetch: async url => {
      warmFetches.push(String(url));
      return { ok: false, json: async () => null };
    },
    requestIdleCallback: fn => idleQueue.push(fn),
    setTimeout: fn => { idleQueue.push(fn); return 1; },
  };
  sandbox.window = sandbox;
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(fs.readFileSync(path.join(DOCS, "sakhiya.js"), "utf-8"), sandbox, { filename: "sakhiya.js" });

  const Sakhiya = sandbox.window.Sakhiya;
  assert.equal(Sakhiya.defaultModel, manifestV1.default_model);
  assert.deepEqual(Object.keys(Sakhiya.models), manifestV1.models.map(m => m.id));
  for (const m of manifestV1.models) {
    assert.equal(Sakhiya.models[m.id].label, m.label);
    assert.equal(Sakhiya.models[m.id].bytes, m.size.bytes);
  }

  // Sakhiya.load() with no arguments defaults to manifest_v1.default_model
  const voice = await Sakhiya.load();
  assert.equal(voice.model, expectedDefault);
  assert.equal(workerMessages[0].type, "init");
  assert.equal(workerMessages[0].modelUrl, ORIGIN + `models/${expectedDefault}/`);
  voice.dispose();

  // Sakhiya.warm() with no arguments defaults to manifest_v1.default_model
  Sakhiya.warm();
  while (idleQueue.length) idleQueue.shift()();
  await new Promise(r => setImmediate(r));
  assert.ok(
    warmFetches.some(u => u.endsWith(`models/${expectedDefault}/config.json`)),
    `Expected Sakhiya.warm() to fetch models/${expectedDefault}/config.json, got: ${JSON.stringify(warmFetches)}`
  );
}

// 2. Verify sakhiya-worker.js control detection & default engineOptions for v3 (champ) vs v2b (dur_mult)
async function testWorkerControls({ cfg, inputNames, expectedControls, expectedRate, expectedPitch }) {
  const posted = [];
  let capturedOpts = null;
  const workerCtx = {
    console,
    Set,
    Promise,
    Math,
    ort: { env: { wasm: { wasmPaths: "", numThreads: 1 } } },
    STYLES: { neutral: { pause_scale: 1, pitch_scale: 1, pitch_shift: 0, energy_scale: 1 } },
    SK: { load: async () => {} },
    SakhiyaWeb: class {
      async init() {
        this.cfg = cfg;
        this.loadMs = 42;
        this.sess = { single: { inputNames } };
      }
      async say(_text, opts) {
        capturedOpts = opts;
        return { wav: new Float32Array(240), sr: 24000, ms: 5, norm: _text, phones: "" };
      }
    },
    importScripts: () => {},
    postMessage: m => posted.push(m),
  };
  workerCtx.self = workerCtx;
  workerCtx.window = workerCtx;
  vm.createContext(workerCtx);
  vm.runInContext(fs.readFileSync(path.join(DOCS, "sakhiya-worker.js"), "utf-8"), workerCtx, {
    filename: "sakhiya-worker.js",
  });

  workerCtx.onmessage({ data: { type: "init", id: 1, base: "https://sakhiya.test/", ort: "https://ort.test/", modelUrl: "https://sakhiya.test/models/x/" } });
  await new Promise(r => setImmediate(r));
  const readyMsg = posted.find(m => m.type === "ready");
  assert.ok(readyMsg, "Worker must emit ready message");
  assert.equal(readyMsg.info.controls, expectedControls);

  workerCtx.onmessage({ data: { type: "speak", id: 2, text: "नमस्ते।", opts: {}, group: 1 } });
  await new Promise(r => setImmediate(r));
  await new Promise(r => setImmediate(r));
  assert.ok(capturedOpts, "Worker must call tts.say with engine options");
  assert.equal(capturedOpts.rate, expectedRate);
  assert.equal(capturedOpts.pitch_shift, expectedPitch);
}

await testWorkerControls({
  cfg: { sample_rate: 24000, frontend: "champ", params: 9287150, default_spk: 0, spk2id: { sakhiya: 0 } },
  inputNames: ["ids", "lang", "spk", "dur_scale", "pitch_shift"],
  expectedControls: true,
  expectedRate: 1.0,
  expectedPitch: 0,
});

await testWorkerControls({
  cfg: { sample_rate: 24000, params: 9710987, default_spk: 2, spk2id: { sakhiya: 2 } },
  inputNames: ["tokens", "stress", "dur_mult", "pitch_add", "energy_add"],
  expectedControls: true,
  expectedRate: 1.12,
  expectedPitch: -0.02,
});

// 3. Verify sayLong() timing (ms > 0, rtf > 0) and champ vs v2b defaults/room_tone_db
{
  const sandbox = { window: { SK: {} }, console, Float32Array, Math, BigInt, performance };
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(fs.readFileSync(path.join(DOCS, "prosody.js"), "utf-8"), sandbox);
  const SK = sandbox.window.SK;

  const champCalls = [];
  const champTts = {
    cfg: { sample_rate: 24000, frontend: "champ" },
    async say(_s, opt) {
      champCalls.push(opt);
      const w = new Float32Array(12000);
      for (let i = 1000; i < 11000; i++) w[i] = 0.25 * Math.sin((2 * Math.PI * 440 * i) / 24000);
      return { wav: w, sr: 24000 };
    },
  };
  const champRes = await SK.sayLong(champTts, "नमस्ते। म सखिया हुँ।", {});
  assert.ok(champRes.ms > 0, `Expected sayLong ms > 0, got ${champRes.ms}`);
  assert.ok(champRes.rtf > 0, `Expected sayLong rtf > 0, got ${champRes.rtf}`);
  assert.equal(champRes.audio_contract.room_tone_db, null, "champ sayLong must report room_tone_db: null");
  assert.ok(champCalls[0].rate > 0.9 && champCalls[0].rate < 1.08, `champ rate should be ~1.0, got ${champCalls[0].rate}`);
  let leadEnergy = 0;
  for (let i = 0; i < 1000; i++) leadEnergy += Math.abs(champRes.wav[i]);
  assert.equal(leadEnergy, 0, "champ sayLong must keep leading silence clean (no room tone)");
}

// 4. Verify all shipped models in docs/compare/manifest.json report non-zero rtf across all 10 clips
{
  const compareManifest = JSON.parse(fs.readFileSync(path.join(DOCS, "compare", "manifest.json"), "utf-8"));
  for (const m of manifestV1.models) {
    const modelClips = compareManifest.clips[m.id] && compareManifest.clips[m.id].sakhiya;
    assert.ok(modelClips, `Expected compare/manifest.json clips for shipped model ${m.id}`);
    assert.equal(Object.keys(modelClips).length, 10, `Expected 10 clips for ${m.id} in compare/manifest.json`);
    for (const [id, clip] of Object.entries(modelClips)) {
      assert.ok(typeof clip.rtf === "number" && clip.rtf > 0, `Expected ${m.id} clip ${id} rtf > 0, got ${clip.rtf}`);
    }
  }
}

console.log("PASS: SDK, worker, sayLong telemetry/champ contract, and compare/manifest.json tests succeeded.");
