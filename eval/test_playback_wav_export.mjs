#!/usr/bin/env node
/**
 * Unit, integration, and benchmark tests for retaining played PCM on Playback for WAV export.
 *
 * Verifies:
 *   1. Post-playback WAV export on PRESETS[0]:
 *      - Zero extra worker `speak` calls when clicking Download WAV after `play()` completes.
 *      - Output matches `{ samples, sampleRate, duration, blob(), url() }` contract.
 *      - Stitched PCM contains trimmed chunks separated by exact zero-filled inter-chunk gaps.
 *      - WAV encoding completes in well under 50 ms.
 *   2. In-flight `playback.toAudio()` during active playback:
 *      - Calling `toAudio()` while chunk 1 is playing awaits remaining queued chunks once.
 *      - Issues zero extra worker `speak` calls and produces bit-identical multi-chunk WAV.
 *   3. Early `playback.stop()` before all chunks finish synthesizing:
 *      - `playback.toAudio()` rejects with a clear incomplete-playback error.
 *      - Studio `download()` catches the rejection and falls back to full `voice.speak()`.
 *   4. Input invalidation in Studio (`app.js`):
 *      - Changing text, clicking a preset, changing model tier, moving any of the 5 sliders,
 *        or clicking Reset invalidates the cached Playback handle and triggers `voice.speak()`.
 *   5. Memory bound:
 *      - Starting a new `voice.play()` or calling `voice.dispose()` releases retained PCM
 *        chunk arrays on the previous Playback handle.
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DOCS = path.resolve(__dirname, "..", "docs");
const SAKHIYA_SRC = fs.readFileSync(path.join(DOCS, "sakhiya.js"), "utf-8");
const APP_SRC = fs.readFileSync(path.join(DOCS, "app.js"), "utf-8");
const TIERS_JSON = fs.readFileSync(path.join(DOCS, "tiers.json"), "utf-8");

const SR = 24000;

function makeSyntheticChunk(seed, activeSamples = 2400) {
  const lead = 1200;
  const tail = 1200;
  const w = new Float32Array(lead + activeSamples + tail);
  for (let i = 0; i < activeSamples; i++) {
    w[lead + i] = 0.5 * Math.sin((2 * Math.PI * (220 + seed * 55) * i) / SR);
  }
  return w;
}

function expectedTrimmed(w, sr) {
  let pk = 1e-6;
  for (let i = 0; i < w.length; i++) {
    const a = Math.abs(w[i]);
    if (a > pk) pk = a;
  }
  const th = pk * 0.03;
  let s = 0, e = w.length;
  while (s < e && Math.abs(w[s]) < th) s++;
  while (e > s && Math.abs(w[e - 1]) < th) e--;
  s = Math.max(0, s - Math.round(0.02 * sr));
  e = Math.min(w.length, e + Math.round(0.05 * sr));
  return w.subarray(s, e);
}

async function flushAsync(turns = 16) {
  for (let i = 0; i < turns; i++) {
    await new Promise(r => setImmediate(r));
  }
}

class MockElement {
  constructor(tag = "div") {
    this.tagName = tag.toUpperCase();
    this.children = [];
    this.dataset = {};
    this.attributes = new Map();
    this.classList = {
      _set: new Set(),
      toggle: (c, force) => {
        if (force === undefined) {
          if (this.classList._set.has(c)) this.classList._set.delete(c);
          else this.classList._set.add(c);
        } else if (force) this.classList._set.add(c);
        else this.classList._set.delete(c);
      },
      contains: c => this.classList._set.has(c),
    };
    this.hidden = false;
    this.value = "";
    this.textContent = "";
    this._innerHTML = "";
    this.onclick = null;
    this.oninput = null;
    this.parentNode = null;
    this.clicked = 0;
  }
  set innerHTML(v) {
    this._innerHTML = String(v);
    if (!v) this.children = [];
  }
  get innerHTML() { return this._innerHTML; }
  get lastElementChild() { return this.children[this.children.length - 1] || null; }
  get lastChild() { return this.children[this.children.length - 1] || this; }
  appendChild(child) {
    child.parentNode = this;
    this.children.push(child);
    return child;
  }
  remove() {
    if (this.parentNode) {
      const idx = this.parentNode.children.indexOf(this);
      if (idx >= 0) this.parentNode.children.splice(idx, 1);
    }
  }
  setAttribute(k, v) { this.attributes.set(k, String(v)); }
  getAttribute(k) { return this.attributes.get(k) ?? null; }
  click() {
    this.clicked++;
    if (typeof this.onclick === "function") this.onclick({ preventDefault() {} });
  }
  querySelector(sel) {
    if (sel === "input" || sel === "button" || sel === "[data-try]" || sel === ".saved") {
      for (const c of this.children) {
        if (sel === "input" && c.tagName === "INPUT") return c;
        if (sel === "button" && c.tagName === "BUTTON") return c;
        if (sel === "[data-try]" && c.dataset.try) return c;
        if (sel === ".saved" && c.className === "saved") return c;
        const nested = c.querySelector(sel);
        if (nested) return nested;
      }
    }
    return null;
  }
}

function createHarness({ manualWorker = false } = {}) {
  const speakCalls = [];
  const cancelCalls = [];
  const downloads = [];
  const createdUrls = new Map();
  const revokedUrls = [];
  let urlSeq = 0;
  let workerInstance = null;
  let chunkSeq = 0;
  const queuedWorkerJobs = [];
  const activeAudioSources = [];

  class MockAudioBuffer {
    constructor(ch, len, sr) {
      this.numberOfChannels = ch;
      this.length = len;
      this.sampleRate = sr;
      this.duration = len / sr;
      this._data = new Float32Array(len);
    }
    copyToChannel(arr) { this._data.set(arr); }
  }

  class MockAudioBufferSourceNode {
    constructor() {
      this.buffer = null;
      this.onended = null;
      this.stopped = false;
    }
    connect() {}
    start() {
      activeAudioSources.push(this);
      if (!manualWorker) {
        setImmediate(() => {
          if (!this.stopped && typeof this.onended === "function") this.onended();
        });
      }
    }
    stop() { this.stopped = true; }
    finishPlayback() {
      if (!this.stopped && typeof this.onended === "function") this.onended();
    }
  }

  class MockAudioContext {
    constructor() {
      this.state = "running";
      this.currentTime = 0;
      this.destination = {};
      this.closed = false;
    }
    resume() { this.state = "running"; }
    close() { this.closed = true; }
    createBuffer(ch, len, sr) { return new MockAudioBuffer(ch, len, sr); }
    createBufferSource() { return new MockAudioBufferSourceNode(); }
  }

  class MockWorker {
    constructor() {
      this.onmessage = null;
      this.onerror = null;
      this.terminated = false;
      this._cancelledGroups = new Set();
      workerInstance = this;
    }
    postMessage(msg) {
      if (this.terminated) return;
      if (msg.type === "init") {
        setImmediate(() => {
          if (this.terminated) return;
          this.onmessage({ data: { type: "status", id: msg.id, stage: "runtime" } });
          this.onmessage({ data: { type: "ready", id: msg.id, info: { sampleRate: SR, loadMs: 10 } } });
        });
      } else if (msg.type === "cancel") {
        this._cancelledGroups.add(msg.group);
        cancelCalls.push(msg.group);
      } else if (msg.type === "speak") {
        speakCalls.push({ id: msg.id, text: msg.text, opts: { ...(msg.opts || {}) }, group: msg.group });
        const runJob = () => {
          if (this.terminated) return;
          if (this._cancelledGroups.has(msg.group)) {
            this.onmessage({ data: { type: "cancelled", id: msg.id } });
            return;
          }
          const wav = makeSyntheticChunk(++chunkSeq);
          this.onmessage({ data: { type: "audio", id: msg.id, wav, sr: SR, ms: 5, norm: msg.text } });
        };
        if (manualWorker) queuedWorkerJobs.push(runJob);
        else setImmediate(runJob);
      }
    }
    terminate() { this.terminated = true; }
  }

  // Minimal DOM for app.js
  const ids = new Map();
  const reg = (id, tag = "div") => {
    const e = new MockElement(tag);
    ids.set("#" + id, e);
    return e;
  };
  const textEl = reg("text", "textarea");
  const countEl = reg("count", "span");
  const presetsEl = reg("presets", "div");
  const slidersEl = reg("sliders", "div");
  const resetEl = reg("reset", "button");
  const goEl = reg("go", "button");
  const goMs = new MockElement("span");
  goMs.textContent = "play_arrow";
  goEl.appendChild(goMs);
  const goLbl = reg("golbl", "span");
  goLbl.textContent = "Speak";
  goEl.appendChild(goLbl);
  const dlEl = reg("dl", "a");
  dlEl.hidden = true;
  const dlLbl = new MockElement("span");
  dlLbl.textContent = "WAV";
  dlEl.appendChild(dlLbl);
  const msgEl = reg("msg", "p");
  const mdlEl = reg("mdl", "span");
  mdlEl.appendChild(new MockElement("i"));
  const rtfEl = reg("rtf", "span");
  rtfEl.appendChild(new MockElement("i"));
  const tiersEl = reg("tiers", "div");
  const modelListEl = reg("modelList", "div");
  const storageEl = reg("storage", "div");
  const storageTotalEl = reg("storageTotal", "span");
  const clearModelsEl = reg("clearModels", "button");
  const themeEl = reg("theme", "button");
  const bodyEl = new MockElement("body");
  bodyEl.appendChild = child => {
    if (child.tagName === "A" && child.download === "sakhiya.wav") {
      downloads.push({ href: child.href, blob: createdUrls.get(child.href) });
    }
    return MockElement.prototype.appendChild.call(bodyEl, child);
  };

  function createElement(tag) {
    const e = new MockElement(tag);
    // Support slider/model-card innerHTML lookups used by app.js
    const origSet = Object.getOwnPropertyDescriptor(MockElement.prototype, "innerHTML").set;
    Object.defineProperty(e, "innerHTML", {
      set(html) {
        origSet.call(this, html);
        const inpMatch = html.match(/id="r_([^"]+)"[^>]*value="([^"]+)"/);
        const valMatch = html.match(/id="v_([^"]+)"/);
        if (inpMatch && valMatch) {
          const inp = new MockElement("input");
          inp.value = inpMatch[2];
          ids.set("#r_" + inpMatch[1], inp);
          const vEl = new MockElement("b");
          ids.set("#v_" + valMatch[1], vEl);
          this.appendChild(vEl);
          this.appendChild(inp);
        }
        const tryMatch = html.match(/data-try="([^"]+)"/);
        if (tryMatch) {
          const b = new MockElement("button");
          b.dataset.try = tryMatch[1];
          this.appendChild(b);
        }
      },
      get() { return this._innerHTML; }
    });
    return e;
  }

  const sandbox = {
    console,
    URL: class extends URL {
      static createObjectURL(blob) {
        const u = `blob:sakhiya-test/${++urlSeq}`;
        createdUrls.set(u, blob);
        return u;
      }
      static revokeObjectURL(u) { revokedUrls.push(u); }
    },
    Blob,
    Promise,
    Map,
    Set,
    Float32Array,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    ArrayBuffer,
    DataView,
    Math,
    JSON,
    Object,
    Number,
    String,
    Error,
    performance,
    Worker: MockWorker,
    AudioContext: MockAudioContext,
    location: { origin: "https://sakhiya.test", href: "https://sakhiya.test/index.html", hash: "" },
    localStorage: { setItem() {}, getItem() { return null; } },
    setTimeout: (fn) => { return setTimeout(fn, 0); },
    clearTimeout,
    requestIdleCallback: () => {},
    fetch: async (url) => {
      if (String(url).includes("tiers.json")) {
        return { ok: true, json: async () => JSON.parse(TIERS_JSON) };
      }
      return { ok: false, status: 404, json: async () => ({}) };
    },
    document: {
      currentScript: { src: "https://sakhiya.test/sakhiya.js" },
      documentElement: { dataset: { theme: "light" } },
      body: bodyEl,
      createElement,
      querySelector(sel) {
        if (sel === "#go .ms") return goMs;
        return ids.get(sel) || null;
      },
      querySelectorAll(sel) {
        if (sel === "#tiers .tier") return tiersEl.children;
        return [];
      },
    },
  };
  sandbox.window = sandbox;
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(SAKHIYA_SRC, sandbox, { filename: "sakhiya.js" });
  vm.runInContext(APP_SRC, sandbox, { filename: "app.js" });

  return {
    sandbox,
    speakCalls,
    cancelCalls,
    downloads,
    queuedWorkerJobs,
    activeAudioSources,
    getWorker: () => workerInstance,
    dom: {
      textEl, presetsEl, slidersEl, resetEl, goEl, dlEl, msgEl, tiersEl, modelListEl,
      slider: k => ids.get("#r_" + k),
    },
  };
}

const unhandled = [];
process.on("unhandledRejection", err => unhandled.push(err));

// ---- Test 1: Post-playback WAV export & PRESETS[0] benchmark ----
{
  const h = createHarness();
  await flushAsync();

  const preset0 = h.dom.textEl.value;
  const expectedChunks = h.sandbox.Sakhiya.chunkText(preset0);
  assert.ok(expectedChunks.length >= 2, `Expected PRESETS[0] to split into multiple chunks, got ${expectedChunks.length}`);

  // Speak PRESETS[0] to completion
  h.dom.goEl.click();
  await flushAsync(32);

  const speakCallsAfterPlay = h.speakCalls.length;
  assert.equal(speakCallsAfterPlay, expectedChunks.length, "play() should issue one worker speak per chunk");

  // Benchmark Download WAV after playback completes
  const t0 = performance.now();
  h.dom.dlEl.click();
  await flushAsync(16);
  const elapsedMs = performance.now() - t0;

  assert.equal(h.speakCalls.length, speakCallsAfterPlay, "Download WAV after play() must issue 0 extra worker speak calls");
  assert.equal(h.downloads.length, 1, "Expected 1 WAV download");
  assert.ok(elapsedMs < 50, `Expected post-playback WAV export < 50 ms, took ${elapsedMs.toFixed(2)} ms`);

  // Inspect WAV header and exact sample count
  const wavBuf = await h.downloads[0].blob.arrayBuffer();
  const dv = new DataView(wavBuf);
  const riff = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  const wave = String.fromCharCode(dv.getUint8(8), dv.getUint8(9), dv.getUint8(10), dv.getUint8(11));
  assert.equal(riff, "RIFF");
  assert.equal(wave, "WAVE");
  assert.equal(dv.getUint32(24, true), SR, "WAV sample rate should be 24000 Hz");
  assert.equal(dv.getUint16(22, true), 1, "WAV should be mono");
  assert.equal(dv.getUint16(34, true), 16, "WAV should be 16-bit PCM");

  // Verify exact stitched length (trimmed chunks + inter-chunk zero-filled gaps)
  let expectedSamples = 0;
  for (let i = 0; i < expectedChunks.length; i++) {
    const trimmed = expectedTrimmed(makeSyntheticChunk(i + 1), SR);
    expectedSamples += trimmed.length;
    if (i < expectedChunks.length - 1) {
      const gap = (expectedChunks[i].para ? 0.42 : 0.2) * 1;
      expectedSamples += Math.round(gap * SR);
    }
  }
  const dataBytes = dv.getUint32(40, true);
  assert.equal(dataBytes, expectedSamples * 2, `Expected ${expectedSamples * 2} PCM bytes, got ${dataBytes}`);

  // Verify gap region between chunk 0 and chunk 1 is zero-filled
  const c0Len = expectedTrimmed(makeSyntheticChunk(1), SR).length;
  const gap0Samples = Math.round((expectedChunks[0].para ? 0.42 : 0.2) * SR);
  for (let i = 0; i < gap0Samples; i++) {
    assert.equal(dv.getInt16(44 + (c0Len + i) * 2, true), 0, `Gap sample ${i} must be 0`);
  }
  console.log(`BENCH: PRESETS[0] post-playback WAV export: ${elapsedMs.toFixed(2)} ms, 0 extra worker speak calls, ${dataBytes} PCM bytes`);
}

// ---- Test 2: Calling playback.toAudio() during active playback awaits remaining chunks once ----
{
  const h = createHarness({ manualWorker: true });
  await flushAsync();

  const voice = await h.sandbox.Sakhiya.load({ model: "v2b" });
  const text = h.dom.textEl.value;
  const chunks = h.sandbox.Sakhiya.chunkText(text);
  const pb = voice.play(text, { lang: "ne", pause: 1.25 });

  assert.equal(h.speakCalls.length, chunks.length, "All chunks queued on worker");
  assert.equal(h.queuedWorkerJobs.length, chunks.length);

  // Resolve only chunk 1 so playback is active while remaining chunks are still in-flight
  h.queuedWorkerJobs.shift()();
  await flushAsync();
  assert.equal(pb.playing, true, "Playback should be active after chunk 1 arrives");

  let resolved = false;
  const audioPromise = pb.toAudio().then(r => { resolved = true; return r; });
  await flushAsync();
  assert.equal(resolved, false, "toAudio() must wait until remaining in-flight chunks finish");

  // Complete remaining chunks in the worker queue (audio nodes still haven't fired onended)
  while (h.queuedWorkerJobs.length) h.queuedWorkerJobs.shift()();
  const audio = await audioPromise;

  assert.equal(resolved, true, "toAudio() should resolve as soon as all chunks are synthesized");
  assert.equal(h.speakCalls.length, chunks.length, "toAudio() must not issue any extra worker speak calls");
  assert.ok(audio.samples instanceof h.sandbox.Float32Array);
  assert.equal(audio.sampleRate, SR);
  assert.equal(audio.duration, audio.samples.length / SR);
  assert.equal(typeof audio.blob, "function");
  assert.equal(typeof audio.url, "function");
  assert.ok(audio.url().startsWith("blob:sakhiya-test/"));

  // Compare with a second toAudio() call after audio playback finishes
  for (const src of h.activeAudioSources) src.finishPlayback();
  await pb.done;
  const audioAfter = await pb.toAudio();
  assert.deepEqual(audio.samples, audioAfter.samples, "In-flight and post-playback toAudio() must produce identical PCM");
}

// ---- Test 3: Early playback.stop() rejects toAudio() and causes Studio download() to fall back to voice.speak() ----
{
  const h = createHarness({ manualWorker: true });
  await flushAsync();

  const text = h.dom.textEl.value;
  const chunks = h.sandbox.Sakhiya.chunkText(text);

  // Start Speak in Studio
  h.dom.goEl.click();
  await flushAsync();

  // Only deliver chunk 1, leaving remaining chunks in-flight
  h.queuedWorkerJobs.shift()();
  await flushAsync();

  // Verify direct SDK toAudio() rejects after early stop
  const activePb = vm.runInContext("lastPlayback", h.sandbox);
  assert.ok(activePb, "Studio should store lastPlayback handle");

  // User clicks Stop mid-utterance (before remaining chunks finish synthesizing)
  h.dom.goEl.click();
  await flushAsync();

  await assert.rejects(
    () => activePb.toAudio(),
    /incomplete|stopped/i,
    "toAudio() must reject with an incomplete-playback error after early stop()"
  );

  // Now user clicks WAV -> download() must fall back to full voice.speak()
  const speakCallsBeforeDl = h.speakCalls.length;
  const dlPromise = vm.runInContext("download()", h.sandbox);
  await flushAsync();
  // Drain the fallback voice.speak() job (and any cancelled playback jobs)
  while (h.queuedWorkerJobs.length) h.queuedWorkerJobs.shift()();
  await dlPromise;

  assert.equal(h.speakCalls.length, speakCallsBeforeDl + 1, "download() must fall back to voice.speak() after early stop");
  assert.equal(h.speakCalls[h.speakCalls.length - 1].group, -1, "Fallback synthesis must be voice.speak() (group -1)");
  assert.equal(h.downloads.length, 1, "Fallback download must still produce a WAV download");
}

// ---- Test 4: Changing text, preset, model tier, any slider, or reset invalidates cached handle ----
{
  const mutations = [
    {
      name: "text edit",
      mutate: h => { h.dom.textEl.value = "नयाँ वाक्य।"; h.dom.textEl.oninput(); },
    },
    {
      name: "preset click",
      mutate: h => { h.dom.presetsEl.children[1].click(); },
    },
    {
      name: "model tier switch",
      mutate: h => {
        const altBtn = h.dom.tiersEl.children.find(b => b.dataset.id === "micro-am2");
        assert.ok(altBtn, "Expected micro-am2 tier button");
        altBtn.click();
      },
    },
    ...["speed", "pause", "expression", "pitch", "energy"].map(sliderKey => ({
      name: `slider ${sliderKey}`,
      mutate: h => {
        const inp = h.dom.slider(sliderKey);
        assert.ok(inp, `Expected slider #r_${sliderKey}`);
        inp.value = sliderKey === "pitch" ? "0.25" : "1.15";
        inp.oninput({ target: inp });
      },
    })),
    {
      name: "reset sliders",
      mutate: h => { h.dom.resetEl.click(); },
    },
  ];

  for (const m of mutations) {
    const h = createHarness();
    await flushAsync();

    // Complete a playback first
    h.dom.goEl.click();
    await flushAsync(32);
    const afterPlayCalls = h.speakCalls.length;
    assert.ok(vm.runInContext("lastPlayback", h.sandbox) !== null, `lastPlayback should be set before ${m.name}`);

    // Apply mutation
    m.mutate(h);
    assert.equal(vm.runInContext("lastPlayback", h.sandbox), null, `lastPlayback must be cleared on ${m.name}`);

    // Click WAV -> must trigger fresh voice.speak()
    h.dom.dlEl.click();
    await flushAsync(24);
    assert.equal(h.speakCalls.length, afterPlayCalls + 1, `Download after ${m.name} must trigger fresh voice.speak()`);
    assert.equal(h.speakCalls[h.speakCalls.length - 1].group, -1, `Fresh synthesis after ${m.name} must use voice.speak()`);
  }
}

// ---- Test 5: Memory bound — only the single most recent Playback retains PCM ----
{
  const h = createHarness();
  await flushAsync();

  const voice = await h.sandbox.Sakhiya.load({ model: "v2b" });
  const pb1 = voice.play("नमस्ते। म सखिया हुँ।", { lang: "ne" });
  await pb1.done;
  assert.ok(Array.isArray(pb1._chunks) && pb1._chunks.length > 0, "Completed pb1 should retain chunk array");

  // Starting a second play() releases pb1's chunks
  const pb2 = voice.play("अर्को वाक्य।", { lang: "ne" });
  await pb2.done;
  assert.equal(pb1._chunks, null, "Starting pb2 must release pb1 chunk array");
  await assert.rejects(() => pb1.toAudio(), /released/i);
  assert.ok(Array.isArray(pb2._chunks) && pb2._chunks.length > 0, "pb2 should retain its own chunk array");

  // Calling voice.dispose() releases pb2's chunks
  voice.dispose();
  assert.equal(pb2._chunks, null, "voice.dispose() must release retained chunk array");
  await assert.rejects(() => pb2.toAudio(), /released/i);
}

await flushAsync();
assert.equal(unhandled.length, 0, `Unexpected unhandled rejections: ${unhandled.map(String).join("; ")}`);

console.log("PASS: playback PCM retention and WAV export tests succeeded.");
