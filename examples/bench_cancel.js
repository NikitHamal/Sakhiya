// Verification tests and before/after benchmark for step-level cancellation,
// bounded lookahead, worker thread detection, and cancelled-group pruning.
//
//   node examples/bench_cancel.js
//
// If onnxruntime-web is installed (or available via NODE_PATH), also runs
// bit-identical waveform checks and real RTF measurements on docs/models/*.
"use strict";

const assert = require("assert");
const fs = require("fs");
const path = require("path");
const vm = require("vm");
const { performance } = require("perf_hooks");

const DOCS = path.join(__dirname, "..", "docs");
const LONG_ARTICLE = [
  "नमस्ते सबैजनालाई।",
  "म सखिया तपाईंको समाचार वाचक।",
  "आजको विशेष प्राविधिक बुलेटिनमा हामी नयाँ उपलब्धिहरूबारे चर्चा गर्नेछौँ।",
  "नेपाल विद्युत प्राधिकरणले थप स्वच्छ ऊर्जा निर्यात गर्ने योजना बनाएको छ।",
  "नेपाल राष्ट्र बैंकका अनुसार डिजिटल कारोबारमा उल्लेखनीय वृद्धि भएको छ।",
  "काठमाडौँ उपत्यकामा आज मौसम आंशिक बदली रहने अनुमान छ।",
  "आन्तरिक तथा अन्तर्राष्ट्रिय हवाई उडानहरू नियमित रूपमा सञ्चालन भइरहेका छन्।",
  "प्रविधिको विकासले शिक्षा र व्यवसायमा सकारात्मक प्रभाव पारेको छ।",
  "युवा उद्यमीहरूले नयाँ सफ्टवेयर र मोबाइल एप निर्माण गरिरहेका छन्।",
  "यो समाचार सुन्नुभएकोमा हार्दिक धन्यवाद।"
].join(" ");

function percentile(values, p) {
  const sorted = values.slice().sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[idx];
}

// ---------- Worker harness running real docs/sakhiya-worker.js + docs/tts.js ----------
function createWorkerHarness({ crossOriginIsolated = false, hardwareConcurrency = 8, stepDelayMs = 12, multiStage = false } = {}) {
  const posted = [];
  const listeners = new Set();

  function makeMockOrt() {
    const mockWav = new Float32Array(2400);
    for (let i = 0; i < mockWav.length; i++) mockWav[i] = Math.sin(i * 0.05) * 0.5;
    class Tensor {
      constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; }
    }
    const sleep = ms => new Promise(r => setTimeout(r, ms));
    return {
      Tensor,
      env: { wasm: { wasmPaths: "", numThreads: 1 } },
      InferenceSession: {
        async create() {
          if (multiStage) {
            return {
              inputNames: ["ids", "spk", "lang", "pitch_shift", "pitch_scale", "energy_scale"],
              async run(feeds) {
                await sleep(stepDelayMs);
                if (feeds.ids) {
                  const T = feeds.ids.dims[1], d = 4;
                  return { x: new Tensor("float32", new Float32Array(T * d), [1, T, d]), logdur: new Tensor("float32", new Float32Array(T).fill(1.2), [1, T]) };
                }
                if (feeds.x) {
                  const F = feeds.x.dims[1];
                  return { mel: new Tensor("float32", new Float32Array(80 * F), [1, 80, F]) };
                }
                return { wav: new Tensor("float32", mockWav.slice(), [1, mockWav.length]) };
              }
            };
          }
          return {
            inputNames: ["tokens", "stress", "voice", "speed", "pitch_shift", "pitch_range", "dur_mult"],
            async run() {
              await sleep(stepDelayMs);
              return { audio: new Tensor("float32", mockWav.slice(), [1, mockWav.length]) };
            }
          };
        }
      }
    };
  }

  const sandbox = {
    console,
    performance,
    setTimeout,
    clearTimeout,
    MessageChannel,
    URL,
    Blob,
    navigator: { hardwareConcurrency },
    crossOriginIsolated,
    postMessage(msg, transfer) {
      const entry = { msg, transfer: transfer || [], t: performance.now() };
      posted.push(entry);
      for (const fn of Array.from(listeners)) fn(entry);
    },
    importScripts(...urls) {
      for (const u of urls) {
        if (String(u).includes("ort.wasm.min.js")) {
          sandbox.ort = makeMockOrt();
          continue;
        }
        const name = String(u).split("?")[0].split("/").pop();
        const filePath = path.join(DOCS, name);
        vm.runInContext(fs.readFileSync(filePath, "utf8"), sandbox, { filename: name });
      }
    },
    async fetch(url) {
      const s = String(url);
      if (s.endsWith("config.json")) {
        const cfg = multiStage
          ? { sample_rate: 24000, single_graph: false, params: 50000000 }
          : JSON.parse(fs.readFileSync(path.join(DOCS, "models", "v2b", "config.json"), "utf8"));
        return { ok: true, json: async () => cfg };
      }
      if (s.endsWith("frontend.json")) {
        const raw = fs.readFileSync(path.join(DOCS, "data", "frontend.json"), "utf8");
        return { ok: true, json: async () => JSON.parse(raw) };
      }
      return { ok: true, arrayBuffer: async () => new ArrayBuffer(16) };
    }
  };
  for (const k of ["Float32Array", "Float64Array", "Int32Array", "Uint32Array", "Uint8Array", "Int16Array", "BigInt64Array"]) {
    sandbox[k] = globalThis[k];
  }
  sandbox.self = sandbox;
  sandbox.window = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(fs.readFileSync(path.join(DOCS, "sakhiya-worker.js"), "utf8"), sandbox, { filename: "sakhiya-worker.js" });
  // Expose internal sets for leak assertions via a helper evaluated in the same context.
  const inspect = vm.runInContext("(() => ({ cancelledSize: cancelled.size, pendingSize: pendingByGroup.size }))", sandbox);

  function send(msg) {
    sandbox.onmessage({ data: msg });
  }
  function waitFor(pred, timeoutMs = 5000) {
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        listeners.delete(handler);
        reject(new Error("Timed out waiting for worker message"));
      }, timeoutMs);
      function handler(entry) {
        if (pred(entry.msg)) {
          clearTimeout(timer);
          listeners.delete(handler);
          resolve(entry);
        }
      }
      listeners.add(handler);
    });
  }

  return { sandbox, posted, send, waitFor, inspect };
}

// ---------- SDK harness running real docs/sakhiya.js ----------
function createSdkHarness() {
  const sentToWorker = [];
  const createdSources = [];
  let workerInstance = null;

  class MockWorker {
    constructor() {
      this.onmessage = null;
      this.onerror = null;
      workerInstance = this;
    }
    postMessage(msg) {
      sentToWorker.push(msg);
      if (msg.type === "init") {
        setTimeout(() => {
          this.onmessage({ data: { type: "ready", id: msg.id, info: { sampleRate: 24000, loadMs: 5, numThreads: 1 } } });
        }, 0);
      }
    }
    terminate() {}
  }

  class MockAudioContext {
    constructor() { this.currentTime = 0; this.state = "running"; this.destination = {}; }
    resume() {}
    close() {}
    createBuffer(ch, len, sr) {
      return { duration: len / sr, copyToChannel() {} };
    }
    createBufferSource() {
      const src = {
        buffer: null,
        onended: null,
        stopped: false,
        connect() {},
        start() {},
        stop() { this.stopped = true; }
      };
      createdSources.push(src);
      return src;
    }
  }

  const sandbox = {
    console,
    performance,
    setTimeout,
    clearTimeout,
    Worker: MockWorker,
    AudioContext: MockAudioContext,
    URL: { createObjectURL: () => "blob:mock", revokeObjectURL() {} },
    Blob: class { constructor(parts) { this.parts = parts; } },
    document: { currentScript: { src: "https://example.test/sakhiya.js" } },
    location: { origin: "https://example.test" }
  };
  for (const k of ["Float32Array", "Int16Array", "DataView", "ArrayBuffer"]) sandbox[k] = globalThis[k];
  sandbox.window = sandbox;
  sandbox.self = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(fs.readFileSync(path.join(DOCS, "sakhiya.js"), "utf8"), sandbox, { filename: "sakhiya.js" });

  function resolveSpeak(id) {
    const wav = new Float32Array(4800);
    for (let i = 0; i < wav.length; i++) wav[i] = Math.sin(i * 0.1) * 0.5;
    workerInstance.onmessage({ data: { type: "audio", id, wav, sr: 24000, ms: 10, norm: "", phones: "" } });
  }

  return { Sakhiya: sandbox.Sakhiya, sentToWorker, createdSources, resolveSpeak, getWorker: () => workerInstance };
}

// ---------- Tests ----------
async function testThreadDetection() {
  const cases = [
    { crossOriginIsolated: false, hardwareConcurrency: 8, maxThreads: undefined, expected: 1 },
    { crossOriginIsolated: true, hardwareConcurrency: 8, maxThreads: undefined, expected: 4 },
    { crossOriginIsolated: true, hardwareConcurrency: 2, maxThreads: undefined, expected: 2 },
    { crossOriginIsolated: true, hardwareConcurrency: 8, maxThreads: 2, expected: 2 },
    { crossOriginIsolated: true, hardwareConcurrency: 8, maxThreads: 1, expected: 1 }
  ];
  for (const c of cases) {
    const h = createWorkerHarness({ crossOriginIsolated: c.crossOriginIsolated, hardwareConcurrency: c.hardwareConcurrency });
    const readyP = h.waitFor(m => m.type === "ready" && m.id === 1);
    h.send({ type: "init", id: 1, base: "/", ort: "/ort/", modelUrl: "/models/v2b/", maxThreads: c.maxThreads });
    const { msg } = await readyP;
    assert.strictEqual(h.sandbox.ort.env.wasm.numThreads, c.expected, `Expected numThreads=${c.expected} for ${JSON.stringify(c)}`);
    assert.strictEqual(msg.info.numThreads, c.expected);
  }
  console.log("PASS  worker thread detection (COOP/COEP + maxThreads override)");
}

async function testStepCancellationAndPruning() {
  const h = createWorkerHarness({ stepDelayMs: 25, multiStage: true });
  const readyP = h.waitFor(m => m.type === "ready" && m.id === 1);
  h.send({ type: "init", id: 1, base: "/", ort: "/ort/", modelUrl: "/models/v2b/" });
  await readyP;

  // Multi-sentence speak cancelled mid-flight should emit { type: "cancelled" } without audio transfer.
  const cancelP = h.waitFor(m => m.id === 2 && (m.type === "cancelled" || m.type === "audio"));
  h.send({ type: "speak", id: 2, group: 1, text: LONG_ARTICLE, opts: { lang: "ne" } });
  await new Promise(r => setTimeout(r, 30));
  const tCancel = performance.now();
  h.send({ type: "cancel", group: 1 });
  const { msg, transfer, t } = await cancelP;
  assert.strictEqual(msg.type, "cancelled", "Expected cancelled reply");
  assert.strictEqual(transfer.length, 0, "Cancelled reply must not transfer audio buffers");
  assert.ok(t - tCancel < 150, `Expected fast cancel (<150ms), got ${(t - tCancel).toFixed(1)}ms`);

  // Wait a tick for finally block, then verify cancelled set is pruned.
  await new Promise(r => setTimeout(r, 10));
  assert.strictEqual(h.inspect().cancelledSize, 0, "Completed cancelled group should be pruned");
  assert.strictEqual(h.inspect().pendingSize, 0, "Pending group map should be empty");

  // Long-lived session stress test: 1000 cancel events must not leak memory.
  for (let g = 2; g <= 1001; g++) {
    h.send({ type: "cancel", group: g });
  }
  const afterStress = h.inspect();
  assert.ok(afterStress.cancelledSize <= 64, `Expected pruned cancelled set <= 64, got ${afterStress.cancelledSize}`);
  console.log(`PASS  step-level cancellation (${(t - tCancel).toFixed(1)} ms) & cancelled-set pruning (size=${afterStress.cancelledSize} after 1000 cancels)`);
}

async function testBoundedLookahead() {
  const sdk = createSdkHarness();
  const voice = await sdk.Sakhiya.load({ model: "v2b", maxThreads: 3 });
  const initMsg = sdk.sentToWorker.find(m => m.type === "init");
  assert.strictEqual(initMsg.maxThreads, 3, "Sakhiya.load should forward maxThreads");

  const chunks = sdk.Sakhiya.chunkText(LONG_ARTICLE);
  assert.ok(chunks.length >= 4, `Expected >= 4 chunks for lookahead test, got ${chunks.length}`);

  // Default lookahead = 2
  sdk.sentToWorker.length = 0;
  const pb = voice.play(LONG_ARTICLE);
  const speaks0 = sdk.sentToWorker.filter(m => m.type === "speak");
  assert.strictEqual(speaks0.length, 2, `Expected at most 2 speak messages initially, got ${speaks0.length}`);

  // Resolve chunk 0 and chunk 1 -> still only 2 dispatched until chunk 0 finishes playing
  sdk.resolveSpeak(speaks0[0].id);
  sdk.resolveSpeak(speaks0[1].id);
  await new Promise(r => setTimeout(r, 10));
  assert.strictEqual(sdk.sentToWorker.filter(m => m.type === "speak").length, 2, "Should stay capped at 2 before chunk 1 finishes");

  // Finish chunk 0 playback -> chunk 2 should now be dispatched
  sdk.createdSources[0].onended();
  await new Promise(r => setTimeout(r, 10));
  assert.strictEqual(sdk.sentToWorker.filter(m => m.type === "speak").length, 3, "Should dispatch 3rd chunk after 1st finishes");

  // Stop playback -> remaining chunks never dispatched
  pb.stop();
  await new Promise(r => setTimeout(r, 10));
  assert.strictEqual(sdk.sentToWorker.filter(m => m.type === "speak").length, 3, "No more chunks dispatched after stop()");
  assert.ok(sdk.sentToWorker.some(m => m.type === "cancel"), "stop() should send cancel message");

  // Legacy unbounded lookahead for A/B benchmark
  sdk.sentToWorker.length = 0;
  const pbLegacy = voice.play(LONG_ARTICLE, { lookahead: Infinity });
  const legacySpeaks = sdk.sentToWorker.filter(m => m.type === "speak");
  assert.strictEqual(legacySpeaks.length, chunks.length, "lookahead: Infinity should dispatch all chunks upfront");
  pbLegacy.stop();
  console.log(`PASS  bounded lookahead (default=2 dispatched 2/${chunks.length} upfront; legacy=Infinity dispatched ${legacySpeaks.length}/${chunks.length})`);
}

// ---------- Before vs After Latency & Voice-Switch TTFA Benchmark ----------
async function runLatencyBenchmark(runs = 15) {
  const stepMs = 15;
  const multiText = LONG_ARTICLE;

  async function measure(mode) {
    const cancelLatencies = [];
    const switchTtfas = [];
    const h = createWorkerHarness({ stepDelayMs: stepMs, multiStage: true });
    const readyP = h.waitFor(m => m.type === "ready" && m.id === 1);
    h.send({ type: "init", id: 1, base: "/", ort: "/ort/", modelUrl: "/models/v2b/" });
    await readyP;

    let id = 10, group = 1;
    for (let i = 0; i < runs; i++) {
      const curId = ++id, curGroup = ++group;
      const doneFirst = h.waitFor(m => m.id === curId && (m.type === "cancelled" || m.type === "audio"));
      if (mode === "legacy") {
        // Legacy behavior: no step-level cancellation (no yieldStep, group ignored inside say)
        h.send({ type: "speak", id: curId, group: -1, text: multiText, opts: { lang: "ne", yieldStep: false } });
      } else {
        h.send({ type: "speak", id: curId, group: curGroup, text: multiText, opts: { lang: "ne", yieldStep: true } });
      }
      await new Promise(r => setTimeout(r, stepMs));
      const tStop = performance.now();
      if (mode === "new") h.send({ type: "cancel", group: curGroup });
      const nextId = ++id, nextGroup = ++group;
      const nextDone = h.waitFor(m => m.id === nextId && m.type === "audio");
      h.send({ type: "speak", id: nextId, group: nextGroup, text: "नमस्ते।", opts: { lang: "ne" } });

      const firstRes = await doneFirst;
      cancelLatencies.push(firstRes.t - tStop);
      const nextRes = await nextDone;
      switchTtfas.push(nextRes.t - tStop);
    }
    return {
      cancelP50: percentile(cancelLatencies, 50),
      cancelP95: percentile(cancelLatencies, 95),
      switchP50: percentile(switchTtfas, 50),
      switchP95: percentile(switchTtfas, 95)
    };
  }

  const before = await measure("legacy");
  const after = await measure("new");
  console.log("\n=== Stop-to-Cancel & Voice-Switch TTFA Benchmark (multi-stage, step=" + stepMs + "ms, n=" + runs + ") ===");
  console.log(`BEFORE (legacy)  cancel p50=${before.cancelP50.toFixed(1)}ms  p95=${before.cancelP95.toFixed(1)}ms | switch TTFA p50=${before.switchP50.toFixed(1)}ms  p95=${before.switchP95.toFixed(1)}ms`);
  console.log(`AFTER  (new)     cancel p50=${after.cancelP50.toFixed(1)}ms  p95=${after.cancelP95.toFixed(1)}ms | switch TTFA p50=${after.switchP50.toFixed(1)}ms  p95=${after.switchP95.toFixed(1)}ms`);
  assert.ok(after.cancelP50 < before.cancelP50, "Expected new cancel p50 to beat legacy");
  assert.ok(after.switchP50 < before.switchP50, "Expected new voice-switch TTFA p50 to beat legacy");
}

// ---------- Optional Real ONNX Bit-Identity & RTF Benchmark ----------
async function runRealOnnxCheck() {
  let ort;
  try { ort = require("onnxruntime-web"); } catch (_) {
    console.log("\nSKIP  real onnxruntime-web RTF & bit-identity check (install onnxruntime-web@1.20.1 to enable)");
    return;
  }
  try { Object.defineProperty(ort.env.wasm, "wasmPaths", { get() { return undefined; }, set() {} }); } catch (_) {}
  const create = ort.InferenceSession.create.bind(ort.InferenceSession);
  ort.InferenceSession.create = (p, o) => create(typeof p === "string" ? new Uint8Array(fs.readFileSync(path.join(DOCS, p))) : p, o);

  const win = { ort, console, performance, setTimeout, clearTimeout, MessageChannel, navigator: { hardwareConcurrency: 4 }, crossOriginIsolated: false };
  for (const k of ["Float32Array", "Float64Array", "Int32Array", "Uint32Array", "Uint8Array", "Int16Array", "BigInt64Array"]) win[k] = globalThis[k];
  win.window = win; win.self = win; win.document = { addEventListener() {} };
  win.fetch = async u => {
    const p = path.join(DOCS, String(u));
    if (!fs.existsSync(p)) return { ok: false, json: async () => ({}) };
    return { ok: true, json: async () => JSON.parse(fs.readFileSync(p, "utf8")), arrayBuffer: async () => fs.readFileSync(p).buffer };
  };
  vm.createContext(win);
  for (const f of ["g2p.js", "voca_frontend.js", "prosody.js", "roman.js", "mixed.js", "tts.js"]) {
    vm.runInContext(fs.readFileSync(path.join(DOCS, f), "utf8"), win, { filename: f });
  }
  await win.SK.load("data/frontend.json");

  const sampleText = "नमस्ते, म सखिया हुँ। नेपालको राजधानी काठमाडौँ हो।";
  console.log("\n=== Real ONNX Bit-Identity & RTF Check ===");
  for (const model of ["femto", "v2b"]) {
    const engine = new win.SakhiyaWeb();
    await engine.init("tiny", "models/" + model + "/", { maxThreads: 1 });

    const t0 = performance.now();
    const base = await engine.say(sampleText, { lang: "ne", rate: 1.0, yieldStep: false });
    const rtfBase = ((performance.now() - t0) / 1000) / (base.wav.length / base.sr);

    const t1 = performance.now();
    const next = await engine.say(sampleText, { lang: "ne", rate: 1.0, yieldStep: true, shouldCancel: () => false });
    const rtfNext = ((performance.now() - t1) / 1000) / (next.wav.length / next.sr);

    const b1 = Buffer.from(base.wav.buffer, base.wav.byteOffset, base.wav.byteLength);
    const b2 = Buffer.from(next.wav.buffer, next.wav.byteOffset, next.wav.byteLength);
    assert.strictEqual(Buffer.compare(b1, b2), 0, `Waveform must be bit-identical for ${model}`);

    // Verify mid-sentence cancellation in sayLong on real model
    let calls = 0, cancelledErr = null;
    try {
      await engine.say(LONG_ARTICLE, { lang: "ne", rate: 1.0, yieldStep: true, shouldCancel: () => (++calls >= 3) });
    } catch (e) { cancelledErr = e; }
    assert.ok(cancelledErr && cancelledErr.cancelled === true, `Expected SakhiyaCancelledError on real ${model}`);

    console.log(`PASS  ${model.padEnd(6)} bit-identical (${base.wav.length} samples) | RTF legacy=${rtfBase.toFixed(4)} new=${rtfNext.toFixed(4)}`);
  }
}

(async () => {
  await testThreadDetection();
  await testStepCancellationAndPruning();
  await testBoundedLookahead();
  await runLatencyBenchmark(12);
  await runRealOnnxCheck();
  console.log("\nALL TESTS PASSED");
})().catch(err => {
  console.error(err);
  process.exit(1);
});
