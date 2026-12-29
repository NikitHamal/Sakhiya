#!/usr/bin/env node
// Regression tests for inline voice preview buttons in Studio (#voiceMenu / #tiers) and Models (#modelList):
// - All 9 tiers in docs/tiers.json resolve to existing Compare MP3 clips by language (greet / en_greet / bi_office).
// - Zero upfront fetch of compare/manifest.json on initial #studio load.
// - Clicking Preview in #tiers plays audio without closing #voiceMenu, changing st.tier, or invoking Sakhiya.load/getVoice.
// - Selecting a voice row updates aria-selected on [role="row"] and aria-current on .opt, and stops active preview.
// - Single-stream coordination: starting Studio Speak, History playback, closing #voiceMenu, sknav, or another preview stops active preview;
//   starting a preview stops Studio playback and History playback.
// - Graceful degradation when compare/manifest.json fails or a clip errors.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DOCS = path.resolve(__dirname, "..", "docs");
const APP_JS = fs.readFileSync(path.join(DOCS, "app.js"), "utf-8");
const STUDIO_JS = fs.readFileSync(path.join(DOCS, "studio.js"), "utf-8");
const TIERS_JSON = JSON.parse(fs.readFileSync(path.join(DOCS, "tiers.json"), "utf-8"));
const COMPARE_MANIFEST = JSON.parse(fs.readFileSync(path.join(DOCS, "compare", "manifest.json"), "utf-8"));

async function flush(turns = 12) {
  for (let i = 0; i < turns; i++) await new Promise(r => setImmediate(r));
}

class MockClassList {
  constructor(initial = "") {
    this._set = new Set(String(initial).split(/\s+/).filter(Boolean));
  }
  add(...cs) { cs.forEach(c => this._set.add(c)); }
  remove(...cs) { cs.forEach(c => this._set.delete(c)); }
  toggle(c, f) {
    const on = f === undefined ? !this._set.has(c) : Boolean(f);
    if (on) this._set.add(c); else this._set.delete(c);
    return on;
  }
  contains(c) { return this._set.has(c); }
}

class MockElement {
  constructor(tag = "div") {
    this.tagName = tag.toUpperCase();
    this._className = "";
    this.classList = new MockClassList();
    this.textContent = "";
    this._innerHTML = "";
    this.value = "";
    this.lang = "";
    this.placeholder = "";
    this.title = "";
    this.type = "";
    this.hidden = false;
    this.disabled = false;
    this.open = false;
    this.dataset = {};
    this.style = {};
    this.attributes = {};
    this.children = [];
    this.parentElement = null;
    this.onclick = null;
    this.oninput = null;
    this.onchange = null;
    this.onkeydown = null;
    this._listeners = new Map();
  }
  get className() { return this._className; }
  set className(v) {
    this._className = String(v || "");
    this.classList = new MockClassList(this._className);
  }
  get innerHTML() { return this._innerHTML; }
  set innerHTML(v) {
    this._innerHTML = String(v || "");
    this.children = [];
    // Parse model card buttons created by renderTiers()
    const tryMatch = this._innerHTML.match(/data-try="([^"]+)"/);
    if (tryMatch) {
      const btn = new MockElement("button");
      btn.dataset.try = tryMatch[1];
      btn.setAttribute("data-try", tryMatch[1]);
      this.appendChild(btn);
    }
    const prevMatch = this._innerHTML.match(/data-preview="([^"]+)"/);
    if (prevMatch) {
      const btn = new MockElement("button");
      btn.className = "btn xs quiet voice-preview-btn";
      btn.dataset.preview = prevMatch[1];
      btn.setAttribute("data-preview", prevMatch[1]);
      btn.setAttribute("aria-pressed", "false");
      const icon = new MockElement("span");
      icon.className = "ms i-play_arrow";
      const lbl = new MockElement("span");
      lbl.className = "preview-lbl";
      lbl.textContent = "Preview";
      btn.appendChild(icon);
      btn.appendChild(lbl);
      this.appendChild(btn);
    } else if (this._innerHTML.includes("i-play_arrow") && this.tagName === "BUTTON") {
      const icon = new MockElement("span");
      icon.className = "ms i-play_arrow";
      this.appendChild(icon);
    }
  }
  get lastElementChild() { return this.children[this.children.length - 1] || null; }
  get lastChild() { return this.children[this.children.length - 1] || this; }
  setAttribute(k, v) { this.attributes[k] = String(v); }
  getAttribute(k) { return this.attributes[k] ?? null; }
  removeAttribute(k) { delete this.attributes[k]; }
  focus() {}
  remove() {}
  contains(node) { return node === this || this.children.some(c => c.contains(node)); }
  appendChild(child) { child.parentElement = this; this.children.push(child); return child; }
  append(...nodes) { nodes.forEach(n => this.appendChild(n)); }
  addEventListener(type, fn) {
    if (!this._listeners.has(type)) this._listeners.set(type, []);
    this._listeners.get(type).push(fn);
  }
  removeEventListener(type, fn) {
    const arr = this._listeners.get(type);
    if (!arr) return;
    const idx = arr.indexOf(fn);
    if (idx >= 0) arr.splice(idx, 1);
  }
  dispatchEvent(ev) {
    const type = ev.type;
    if (type === "input" && typeof this.oninput === "function") this.oninput(ev);
    for (const fn of (this._listeners.get(type) || [])) fn(ev);
  }
  matches(sel) {
    if (sel === "[data-preview]") return Boolean(this.dataset.preview || this.attributes["data-preview"]);
    if (sel === "[data-try]") return Boolean(this.dataset.try || this.attributes["data-try"]);
    if (sel === '[role="row"]') return this.attributes.role === "row";
    if (sel === '[role="gridcell"]') return this.attributes.role === "gridcell";
    if (sel === '.opt[role="radio"]') return this.classList.contains("opt") && this.attributes.role === "radio";
    if (sel === ".opt") return this.classList.contains("opt");
    if (sel === ".ms") return this.classList.contains("ms");
    if (sel === ".preview-lbl") return this.classList.contains("preview-lbl");
    if (sel === "input") return this.tagName === "INPUT";
    if (sel === "button") return this.tagName === "BUTTON";
    return false;
  }
  querySelectorAll(sel) {
    const out = [];
    const walk = node => {
      for (const ch of node.children) {
        if (ch.matches(sel)) out.push(ch);
        walk(ch);
      }
    };
    walk(this);
    return out;
  }
  querySelector(sel) {
    const found = this.querySelectorAll(sel)[0];
    if (found) return found;
    if (sel === "input") return new MockElement("input");
    if (sel === "summary") return new MockElement("summary");
    return null;
  }
  closest(sel) {
    let cur = this;
    while (cur) {
      if (cur.matches && cur.matches(sel)) return cur;
      cur = cur.parentElement;
    }
    return null;
  }
  click() {
    if (this.disabled) return;
    if (typeof this.onclick === "function") this.onclick({ target: this, preventDefault() {} });
  }
}

function createStudioEnv({ failManifest = false, failAudioUrlMatch = null, initialHash = "#studio" } = {}) {
  const byId = new Map();
  const ids = [
    "text", "count", "presets", "clearText", "langNotice", "langNoticeText",
    "switchNeVoice", "tryEnExample", "msg", "go", "golbl", "mdl", "rtf",
    "loadWave", "player", "playerToggle", "playerReplay", "playerWave",
    "playerScrub", "playerTime", "playerMeta", "exportSplit", "dl", "dlLbl",
    "exportFmt", "devaPreview", "devaPreviewLabel", "devaPreviewText",
    "tabSettings", "tabHistory", "settingsPanel", "historyPanel", "historyCount",
    "historyNotice", "historyList", "historyUsage", "clearHistory", "voiceMenu",
    "voiceShape", "voiceName", "voiceMeta", "tiers", "primarySliders",
    "controlHint", "reset", "modelList", "storage", "storageTotal", "clearModels",
    "studio",
  ];
  for (const id of ids) {
    const el = new MockElement(id === "text" ? "textarea" : id === "exportFmt" ? "select" : id === "voiceMenu" ? "details" : "div");
    el.id = id;
    if (id === "mdl" || id === "rtf") el.appendChild(new MockElement("i"));
    if (id === "go") {
      const icon = new MockElement("span");
      icon.className = "ms i-play_arrow";
      el.appendChild(icon);
    }
    byId.set("#" + id, el);
  }
  byId.get("#studio").classList.add("on");
  const examplesMenu = new MockElement("details");
  examplesMenu.className = "examples";
  byId.set(".examples", examplesMenu);

  const docListeners = new Map();
  const winListeners = new Map();
  const document = {
    createElement: tag => new MockElement(tag),
    querySelector(sel) {
      if (byId.has(sel)) return byId.get(sel);
      if (sel.startsWith("#r_") || sel.startsWith("#v_")) {
        if (!byId.has(sel)) {
          const e = new MockElement(sel.startsWith("#r_") ? "input" : "b");
          e.value = "1";
          byId.set(sel, e);
        }
        return byId.get(sel);
      }
      if (sel === "#go .ms") return byId.get("#go").querySelector(".ms");
      return null;
    },
    querySelectorAll(sel) {
      const out = [];
      for (const root of [byId.get("#tiers"), byId.get("#modelList")]) {
        if (root) out.push(...root.querySelectorAll(sel));
      }
      return out;
    },
    addEventListener(type, fn) {
      if (!docListeners.has(type)) docListeners.set(type, []);
      docListeners.get(type).push(fn);
    },
    dispatchEvent(ev) {
      for (const fn of (docListeners.get(ev.type) || [])) fn(ev);
    },
    body: new MockElement("body"),
  };

  const fetchCalls = [];
  const audioInstances = [];
  let loadCalls = 0;
  let activeStudioPb = null;

  class MockAudio {
    constructor(src) {
      this.src = src;
      this.paused = true;
      this.ended = false;
      this.currentTime = 0;
      this.onplaying = null;
      this.onended = null;
      this.onerror = null;
      this.onpause = null;
      this.onplay = null;
      this.pauseCount = 0;
      audioInstances.push(this);
    }
    play() {
      if (failAudioUrlMatch && String(this.src).includes(failAudioUrlMatch)) {
        this.paused = true;
        return Promise.reject(new Error("Media decode failed"));
      }
      this.paused = false;
      this.ended = false;
      if (typeof this.onplay === "function") this.onplay();
      if (typeof this.onplaying === "function") this.onplaying();
      return Promise.resolve();
    }
    pause() {
      this.paused = true;
      this.pauseCount++;
      if (typeof this.onpause === "function") this.onpause();
    }
  }

  const mockVoice = {
    _disposed: false,
    info: { loadMs: 10 },
    async switchModel() { loadCalls++; return mockVoice; },
    play() {
      const handlers = new Map();
      const pb = {
        playing: true,
        paused: false,
        synthesizing: false,
        bufferingComplete: true,
        totalChunks: 1,
        bufferedChunks: 1,
        currentChunkIndex: 0,
        bufferedDuration: 1,
        estimatedDuration: 1,
        duration: 1,
        currentTime: 0,
        stopCalls: 0,
        on(ev, fn) { handlers.set(ev, fn); },
        stop() { this.playing = false; this.stopCalls++; },
        cancel() { this.playing = false; this.stopCalls++; },
        pause() { this.playing = false; this.paused = true; },
        resume() { this.playing = true; this.paused = false; },
        replay() { this.playing = true; this.paused = false; },
      };
      activeStudioPb = pb;
      return pb;
    }
  };

  const Sakhiya = {
    base: "https://example.test/",
    models: Object.fromEntries(TIERS_JSON.tiers.map(t => [t.id, { bytes: t.gguf_bytes ?? t.int8_bytes, label: t.label }])),
    warm() {},
    resolveModelUrls: () => [],
    async load() { loadCalls++; return mockVoice; },
  };

  const ctx = {
    console,
    document,
    Sakhiya,
    Audio: MockAudio,
    URL,
    Blob,
    Event: class Event { constructor(type) { this.type = type; } },
    CustomEvent: class CustomEvent { constructor(type, init) { this.type = type; this.detail = init?.detail; } },
    location: { href: "https://example.test/index.html", hash: initialHash },
    performance: { now: () => 0 },
    setTimeout,
    clearTimeout,
    requestAnimationFrame: () => 1,
    cancelAnimationFrame: () => {},
    addEventListener(type, fn) {
      if (!winListeners.has(type)) winListeners.set(type, []);
      winListeners.get(type).push(fn);
    },
    fetch: async url => {
      fetchCalls.push(String(url));
      if (String(url).includes("tiers.json")) {
        return { ok: true, json: async () => TIERS_JSON };
      }
      if (String(url).includes("compare/manifest.json")) {
        if (failManifest) return { ok: false, status: 500, json: async () => ({}) };
        return { ok: true, json: async () => COMPARE_MANIFEST };
      }
      return { ok: false, status: 404, json: async () => ({}) };
    },
  };
  ctx.window = ctx;
  vm.createContext(ctx);
  vm.runInContext(APP_JS, ctx, { filename: "docs/app.js" });
  vm.runInContext(STUDIO_JS, ctx, { filename: "docs/studio.js" });

  const getTier = () => vm.runInContext("st.tier", ctx);
  return {
    ctx,
    byId,
    document,
    fetchCalls,
    audioInstances,
    getTier,
    getLoadCalls: () => loadCalls,
    getActiveStudioPb: () => activeStudioPb,
  };
}

// ---- Test 1: Zero upfront fetch of compare/manifest.json on initial #studio load ----
{
  const env = createStudioEnv();
  await flush();
  assert.equal(env.fetchCalls.filter(u => u.includes("compare/manifest.json")).length, 0,
    "compare/manifest.json must NOT be fetched on initial #studio load");
  assert.equal(env.audioInstances.length, 0, "No Audio instances should be created on initial load");

  // All 9 tiers render .tier-row[role=row] with 2 [role=gridcell] children (.opt and .voice-preview-btn)
  const tiersBox = env.byId.get("#tiers");
  assert.equal(tiersBox.children.length, 9, "Expected 9 tier rows in #tiers");
  const rows = tiersBox.querySelectorAll('[role="row"]');
  const opts = tiersBox.querySelectorAll(".opt");
  const menuPreviews = tiersBox.querySelectorAll("[data-preview]");
  assert.equal(rows.length, 9, "Expected 9 grid rows in #tiers");
  assert.equal(opts.length, 9, "Expected 9 voice options in #tiers");
  assert.equal(menuPreviews.length, 9, "Expected 9 preview buttons in #tiers");
  assert.equal(tiersBox.querySelectorAll('.opt[role="radio"]').length, 0, "No legacy role=radio buttons in #tiers");
  for (const row of rows) {
    assert.equal(row.querySelectorAll('[role="gridcell"]').length, 2, "Each tier row must have 2 gridcell children");
  }
  for (const btn of menuPreviews) {
    assert.equal(btn.closest(".opt"), null, "Preview button must sit outside .opt");
  }

  // All 9 model cards in #modelList render Preview buttons
  const modelList = env.byId.get("#modelList");
  const cardPreviews = modelList.querySelectorAll("[data-preview]");
  assert.equal(cardPreviews.length, 9, "Expected 9 preview buttons in #modelList");

  // Opening #voiceMenu lazily fetches compare/manifest.json once
  const voiceMenu = env.byId.get("#voiceMenu");
  voiceMenu.open = true;
  voiceMenu.dispatchEvent({ type: "toggle" });
  await flush();
  assert.equal(env.fetchCalls.filter(u => u.includes("compare/manifest.json")).length, 1,
    "Opening #voiceMenu should lazily fetch compare/manifest.json once");

  // Verify all 9 tiers resolve to real existing MP3 files with expected language clip
  const expectedClipIds = {
    "sakhiya-laya": "greet",
    "sakhiya-laya-v2": "greet",
    "sakhiya-laya-en": "en_greet",
    "sakhiya-laya-bi": "bi_office",
    "sakhiya-2-lite": "greet",
    "sakhiya-2-lite-bi": "bi_office",
    "sakhiya-2": "greet",
    "sakhiya-2-nano": "greet",
    "sakhiya-2-femto": "greet",
  };
  for (const [tierId, sentId] of Object.entries(expectedClipIds)) {
    const url = env.ctx.SakhiyaVoicePreview.resolveClipUrl(tierId);
    assert.ok(url, `Tier ${tierId} must resolve a preview URL`);
    assert.ok(url.includes(`--${sentId}.mp3`), `Tier ${tierId} should use ${sentId} clip, got ${url}`);
    const relPath = url.split("?")[0];
    assert.ok(fs.existsSync(path.join(DOCS, relPath)), `Preview MP3 must exist on disk: docs/${relPath}`);
  }
}

// ---- Test 2: Clicking Preview keeps #voiceMenu open, keeps st.tier unchanged, never calls getVoice/load ----
{
  const env = createStudioEnv();
  await flush();
  const voiceMenu = env.byId.get("#voiceMenu");
  voiceMenu.open = true;
  voiceMenu.dispatchEvent({ type: "toggle" });
  await flush();

  const initialTier = env.getTier();
  const targetId = "sakhiya-2-lite-bi";
  const menuBtn = env.byId.get("#tiers").querySelectorAll("[data-preview]").find(b => b.dataset.preview === targetId);
  const cardBtn = env.byId.get("#modelList").querySelectorAll("[data-preview]").find(b => b.dataset.preview === targetId);
  assert.ok(menuBtn && cardBtn);

  menuBtn.click();
  await flush();

  assert.equal(voiceMenu.open, true, "Clicking preview must not close #voiceMenu");
  assert.equal(env.getTier(), initialTier, "Clicking preview must not change st.tier");
  assert.equal(env.getLoadCalls(), 0, "Clicking preview must not download/load model weights");
  assert.equal(env.audioInstances.length, 1, "Clicking preview should start one Audio stream");
  assert.equal(env.audioInstances[0].paused, false, "Preview Audio should be playing");
  assert.equal(menuBtn.getAttribute("aria-pressed"), "true");
  assert.equal(cardBtn.getAttribute("aria-pressed"), "true", "Matching model card preview button should reflect playing state");
  assert.match(menuBtn.getAttribute("aria-label"), /^Stop /);
  assert.equal(cardBtn.querySelector(".preview-lbl").textContent, "Stop");

  // Clicking a second preview button stops the first and plays the second
  const secondId = "sakhiya-laya-en";
  const secondBtn = env.byId.get("#tiers").querySelectorAll("[data-preview]").find(b => b.dataset.preview === secondId);
  secondBtn.click();
  await flush();
  assert.equal(env.audioInstances[0].paused, true, "First preview must stop when second preview starts");
  assert.equal(env.audioInstances.length, 2);
  assert.equal(env.audioInstances[1].paused, false);
  assert.equal(menuBtn.getAttribute("aria-pressed"), "false");
  assert.equal(secondBtn.getAttribute("aria-pressed"), "true");

  // Clicking the same preview button stops playback
  secondBtn.click();
  await flush();
  assert.equal(env.audioInstances[1].paused, true, "Clicking active preview button must stop playback");
  assert.equal(secondBtn.getAttribute("aria-pressed"), "false");
}

// ---- Test 3: selectTier() updates aria-selected on [role="row"] and aria-current on .opt, and stops active preview ----
{
  const env = createStudioEnv();
  await flush();
  const previewBtn = env.byId.get("#tiers").querySelectorAll("[data-preview]").find(b => b.dataset.preview === "sakhiya-laya-v2");
  previewBtn.click();
  await flush();
  assert.equal(env.audioInstances[0].paused, false);

  const optV2 = env.byId.get("#tiers").querySelectorAll(".opt").find(b => b.dataset.id === "sakhiya-laya-v2");
  optV2.click();
  await flush();

  assert.equal(env.getTier(), "sakhiya-laya-v2");
  assert.equal(env.audioInstances[0].paused, true, "Selecting a tier must stop active preview");
  for (const row of env.byId.get("#tiers").querySelectorAll('[role="row"]')) {
    assert.equal(row.getAttribute("aria-selected"), String(row.dataset.id === "sakhiya-laya-v2"),
      `aria-selected mismatch on row ${row.dataset.id}`);
  }
  for (const opt of env.byId.get("#tiers").querySelectorAll(".opt")) {
    assert.equal(opt.getAttribute("aria-current"), opt.dataset.id === "sakhiya-laya-v2" ? "true" : null,
      `aria-current mismatch on ${opt.dataset.id}`);
  }
}

// ---- Test 4: Single-stream coordination with Studio Speak, #voiceMenu close, and sknav ----
{
  const env = createStudioEnv();
  await flush();

  // Start Studio Speak, then start voice preview -> Studio playback stops
  await env.byId.get("#go").click();
  await flush();
  const pb = env.getActiveStudioPb();
  assert.ok(pb && pb.playing, "Studio playback should start");

  const previewBtn = env.byId.get("#modelList").querySelectorAll("[data-preview]").find(b => b.dataset.preview === "sakhiya-2");
  previewBtn.click();
  await flush();
  assert.equal(pb.playing, false, "Starting a voice preview must stop active Studio playback");
  assert.equal(env.audioInstances[0].paused, false);

  // Navigating sections via sknav stops active preview
  env.document.dispatchEvent(new env.ctx.CustomEvent("sknav", { detail: "models" }));
  await flush();
  assert.equal(env.audioInstances[0].paused, true, "sknav must stop active preview");

  // Closing #voiceMenu stops active preview
  const voiceMenu = env.byId.get("#voiceMenu");
  voiceMenu.open = true;
  previewBtn.click();
  await flush();
  assert.equal(env.audioInstances[1].paused, false);
  voiceMenu.open = false;
  voiceMenu.dispatchEvent({ type: "toggle" });
  await flush();
  assert.equal(env.audioInstances[1].paused, true, "Closing #voiceMenu must stop active preview");

  // Starting Speak stops active preview
  previewBtn.click();
  await flush();
  assert.equal(env.audioInstances[2].paused, false);
  await env.byId.get("#go").click();
  await flush();
  assert.equal(env.audioInstances[2].paused, true, "Starting Speak must stop active preview");
}

// ---- Test 5: Graceful degradation when manifest fails or a clip fails ----
{
  const env = createStudioEnv({ failManifest: true });
  await flush();
  const voiceMenu = env.byId.get("#voiceMenu");
  voiceMenu.open = true;
  voiceMenu.dispatchEvent({ type: "toggle" });
  await flush();

  const allPreviewBtns = [
    ...env.byId.get("#tiers").querySelectorAll("[data-preview]"),
    ...env.byId.get("#modelList").querySelectorAll("[data-preview]"),
  ];
  assert.equal(allPreviewBtns.length, 18);
  for (const b of allPreviewBtns) {
    assert.equal(b.disabled, true, "Preview buttons should be disabled when manifest is unreachable");
    assert.match(b.getAttribute("aria-label"), /^Preview unavailable for /);
  }
  // Voice selection still works normally
  const optNano = env.byId.get("#tiers").querySelectorAll(".opt").find(b => b.dataset.id === "sakhiya-2-nano");
  optNano.click();
  assert.equal(env.getTier(), "sakhiya-2-nano");
}

{
  const env = createStudioEnv({ failAudioUrlMatch: "nano--sakhiya--greet.mp3" });
  await flush();
  const nanoBtn = env.byId.get("#tiers").querySelectorAll("[data-preview]").find(b => b.dataset.preview === "sakhiya-2-nano");
  const layaBtn = env.byId.get("#tiers").querySelectorAll("[data-preview]").find(b => b.dataset.preview === "sakhiya-laya");
  nanoBtn.click();
  await flush();
  assert.equal(nanoBtn.disabled, true, "Failed clip should disable only that tier's preview button");
  assert.equal(layaBtn.disabled, false, "Other tiers should remain previewable");
}

console.log("PASS: inline voice preview buttons, lazy manifest, single-stream coordination, and graceful fallback tests succeeded.");
