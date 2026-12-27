#!/usr/bin/env node
// Automated Studio tests for selection-aware Speak:
// - Selection tracking updates #golbl, #go aria-label, and #count (excluding <break /> tags)
// - Whitespace-only and <break />-only selections fall back to full-script synthesis
// - Pointer-down snapshot retention survives blur/selection collapse before click
// - Ctrl+Enter / Cmd+Enter speaks active selection; Ctrl+Shift+Enter / Cmd+Shift+Enter forces full script
// - #devaPreview scopes comparison to the selected slice and hides when unchanged
// - updateLangNotice scopes to the selected slice on English voice
// - #playerMeta prefixes "Selection:" during partial playback, #exportSplit exports partial clip,
//   and partial auditions are excluded from SakhiyaHistory
// - Clicking #go while playing still stops playback immediately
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

async function flush(turns = 12) {
  for (let i = 0; i < turns; i++) await new Promise(r => setImmediate(r));
}

class MockClassList {
  constructor() { this._set = new Set(); }
  add(c) { this._set.add(c); }
  remove(c) { this._set.delete(c); }
  toggle(c, f) { const on = f === undefined ? !this._set.has(c) : Boolean(f); if (on) this._set.add(c); else this._set.delete(c); return on; }
  contains(c) { return this._set.has(c); }
}

class MockElement {
  constructor(tag = "div") {
    this.tagName = tag.toUpperCase();
    this.className = "";
    this.classList = new MockClassList();
    this.textContent = "";
    this.innerHTML = "";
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
    this.selectionStart = 0;
    this.selectionEnd = 0;
    this._listeners = new Map();
  }
  get lastElementChild() { return this.children[this.children.length - 1] || null; }
  get lastChild() { return this.children[this.children.length - 1] || this; }
  setAttribute(k, v) { this.attributes[k] = String(v); }
  getAttribute(k) { return this.attributes[k] ?? null; }
  removeAttribute(k) { delete this.attributes[k]; }
  focus() {}
  remove() {}
  setSelectionRange(start, end) {
    this.selectionStart = start;
    this.selectionEnd = end;
  }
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
    const i = arr.indexOf(fn);
    if (i >= 0) arr.splice(i, 1);
  }
  dispatchEvent(ev) {
    const type = ev.type;
    if (type === "input" && typeof this.oninput === "function") this.oninput(ev);
    if (type === "change" && typeof this.onchange === "function") this.onchange(ev);
    for (const fn of [...(this._listeners.get(type) || [])]) fn(ev);
  }
  querySelector(sel) {
    if (sel === "input" || sel === "button" || sel === "summary" || sel === ".ms" || sel === "[data-try]") {
      return this.children[0] || new MockElement("span");
    }
    return null;
  }
  querySelectorAll() { return []; }
  closest() { return null; }
  click() {
    const ev = { target: this, preventDefault() {} };
    if (typeof this.onclick === "function") this.onclick(ev);
    for (const fn of [...(this._listeners.get("click") || [])]) fn(ev);
  }
}

function createStudioEnv() {
  const byId = new Map();
  const docListeners = new Map();
  const downloads = [];
  const historyAdded = [];
  const historyItems = [];
  const playCalls = [];
  let stopCount = 0;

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
    const el = new MockElement(id === "text" ? "textarea" : id === "exportFmt" ? "select" : "div");
    el.id = id;
    if (id === "mdl" || id === "rtf") el.appendChild(new MockElement("i"));
    if (id === "go") {
      const icon = new MockElement("span");
      icon.className = "ms i-play_arrow";
      el.appendChild(icon);
    }
    if (id === "exportFmt") el.value = "wav";
    byId.set("#" + id, el);
  }
  const countWrap = new MockElement("span");
  countWrap.title = "Characters";
  countWrap.appendChild(byId.get("#count"));

  byId.get("#studio").classList.add("on");
  const examplesMenu = new MockElement("details");
  examplesMenu.className = "examples";
  byId.set(".examples", examplesMenu);

  const document = {
    activeElement: null,
    createElement: tag => {
      const e = new MockElement(tag);
      if (tag === "a") {
        e.click = () => downloads.push({ href: e.href, download: e.download });
      }
      return e;
    },
    querySelector(sel) {
      if (sel === "#go .ms") return byId.get("#go").children[0];
      if (byId.has(sel)) return byId.get(sel);
      if (sel.startsWith("#r_") || sel.startsWith("#v_")) {
        if (!byId.has(sel)) {
          const e = new MockElement(sel.startsWith("#r_") ? "input" : "b");
          e.value = "1";
          byId.set(sel, e);
        }
        return byId.get(sel);
      }
      return null;
    },
    querySelectorAll() { return []; },
    addEventListener(type, fn) {
      if (!docListeners.has(type)) docListeners.set(type, []);
      docListeners.get(type).push(fn);
    },
    dispatchEvent(ev) {
      for (const fn of [...(docListeners.get(ev.type) || [])]) fn(ev);
    },
    body: new MockElement("body"),
  };

  let lastPb = null;
  let nextBlobId = 1;
  const mockVoice = {
    _disposed: false,
    info: { loadMs: 10 },
    async switchModel() { return mockVoice; },
    play(text, opts) {
      playCalls.push({ text, opts });
      const handlers = new Map();
      const fakeBlob = new Blob([new Uint8Array([82, 73, 70, 70, nextBlobId++])], { type: "audio/wav" });
      const pb = {
        text,
        playing: true,
        paused: false,
        currentTime: 0,
        duration: 1.5,
        bufferedDuration: 1.5,
        estimatedDuration: 1.5,
        bufferedChunks: 1,
        totalChunks: 1,
        bufferingComplete: true,
        synthesizing: false,
        currentChunkIndex: 0,
        lastOpts: opts,
        on(ev, fn) {
          if (!handlers.has(ev)) handlers.set(ev, []);
          handlers.get(ev).push(fn);
          return pb;
        },
        emit(ev, payload) {
          for (const fn of [...(handlers.get(ev) || [])]) fn(payload);
        },
        stop() {
          stopCount++;
          pb.playing = false;
          pb.emit("state", { state: "stopped", bufferingComplete: pb.bufferingComplete });
        },
        cancel() {
          pb.playing = false;
          pb.synthesizing = false;
        },
        wavBlob() { return fakeBlob; },
        async exportAudio(fmt) {
          return { blob: fakeBlob, format: fmt || "wav", ext: fmt || "wav", fallback: false };
        },
      };
      lastPb = pb;
      return pb;
    },
  };

  const SakhiyaHistory = {
    async init() { return { mode: "indexeddb" }; },
    async list() { return [...historyItems]; },
    makeSnippet: s => String(s || "").trim().slice(0, 60),
    makeFilename: (id, ts) => `sakhiya-${id}-${ts}.wav`,
    formatBytes: b => `${b} B`,
    async add(entry) {
      const item = { id: "take-" + (historyAdded.length + 1), ...entry };
      historyAdded.push(item);
      historyItems.unshift(item);
      return { items: [...historyItems], evictedIds: [], mode: "indexeddb" };
    },
    async remove(id) {
      const idx = historyItems.findIndex(x => x.id === id);
      if (idx >= 0) historyItems.splice(idx, 1);
      return { items: [...historyItems], mode: "indexeddb" };
    },
    async clear() {
      historyItems.length = 0;
      return { items: [], mode: "indexeddb" };
    },
  };

  let blobUrlSeq = 1;
  const MockURL = class extends URL {};
  MockURL.createObjectURL = () => `blob:mock-${blobUrlSeq++}`;
  MockURL.revokeObjectURL = () => {};

  const sandbox = {
    console,
    Math,
    Map,
    Set,
    Promise,
    Number,
    String,
    Array,
    Object,
    Boolean,
    Date,
    Blob,
    Uint8Array,
    URL: MockURL,
    Event: class Event { constructor(type) { this.type = type; } },
    performance: { now: () => 0 },
    setTimeout,
    clearTimeout,
    requestAnimationFrame: () => 1,
    cancelAnimationFrame: () => {},
    location: { href: "https://example.org/docs/", hash: "#studio" },
    addEventListener() {},
    document,
    fetch: async url => {
      if (String(url) === "tiers.json") return { ok: true, async json() { return structuredClone(TIERS_JSON); } };
      throw new Error("Unexpected fetch: " + url);
    },
    Sakhiya: {
      base: "https://example.org/docs/",
      models: {
        "sakhiya-laya": { label: "Sakhiya Laya", lang: "ne" },
        "sakhiya-laya-en": { label: "Sakhiya Laya EN", lang: "en" },
        "sakhiya-laya-bi": { label: "Sakhiya Laya Bilingual", lang: "ne-en" },
      },
      resolveModelUrls: (b, id) => [`${b}models/${id}/`],
      warm() {},
      async load() { return mockVoice; },
    },
    SakhiyaHistory,
    MC: { supported: false },
  };
  sandbox.window = sandbox;
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(APP_JS, sandbox, { filename: "docs/app.js" });
  vm.runInContext(STUDIO_JS, sandbox, { filename: "docs/studio.js" });
  return {
    sandbox,
    document,
    byId,
    playCalls,
    historyAdded,
    downloads,
    getLastPb: () => lastPb,
    getStopCount: () => stopCount,
    selectTier: (id, opts) => sandbox.selectTier(id, opts),
  };
}

const env = createStudioEnv();
await flush(20);

const ta = env.byId.get("#text");
const go = env.byId.get("#go");
const golbl = env.byId.get("#golbl");
const count = env.byId.get("#count");
const playerMeta = env.byId.get("#playerMeta");
const exportSplit = env.byId.get("#exportSplit");
const dl = env.byId.get("#dl");
const preview = env.byId.get("#devaPreview");
const previewText = env.byId.get("#devaPreviewText");
const langNotice = env.byId.get("#langNotice");

// Helper to select a substring inside #text
function selectRange(start, end) {
  env.document.activeElement = ta;
  ta.setSelectionRange(start, end);
  ta.dispatchEvent(new env.sandbox.Event("select"));
}

// 1. Highlighting a phrase updates #golbl, #go aria-label, and #count (excluding <break /> tags)
const scriptWithBreak = 'पहिलो वाक्य। <break time="1.0s" /> दोस्रो वाक्य।';
ta.value = scriptWithBreak;
ta.setSelectionRange(0, 0);
ta.dispatchEvent(new env.sandbox.Event("input"));
const totalWithoutBreak = "पहिलो वाक्य।  दोस्रो वाक्य।".length;
assert.equal(String(count.textContent), String(totalWithoutBreak));
assert.equal(golbl.textContent, "Speak");
assert.equal(go.getAttribute("aria-label"), "Speak");

const phrase = "पहिलो वाक्य।";
selectRange(0, phrase.length);
assert.equal(golbl.textContent, "Speak selection", "#golbl must switch to Speak selection");
assert.equal(go.getAttribute("aria-label"), "Speak selection", "#go aria-label must switch to Speak selection");
assert.equal(count.textContent, `${phrase.length} / ${totalWithoutBreak}`, "#count must show selected / total characters");

// Selection including a <break /> tag excludes the tag from selected count
const withBreakEnd = scriptWithBreak.indexOf("दोस्रो");
selectRange(0, withBreakEnd);
const selectedWithoutBreak = "पहिलो वाक्य।  ".length;
assert.equal(count.textContent, `${selectedWithoutBreak} / ${totalWithoutBreak}`, "#count must exclude <break /> tags from selected count");

// Collapsing selection restores Speak and plain total count
selectRange(0, 0);
assert.equal(golbl.textContent, "Speak");
assert.equal(go.getAttribute("aria-label"), "Speak");
assert.equal(String(count.textContent), String(totalWithoutBreak));

// 2. Whitespace-only or isolated <break /> highlight is treated as no active selection
const breakStart = scriptWithBreak.indexOf("<break");
const breakEnd = scriptWithBreak.indexOf("/>") + 2;
selectRange(breakStart - 1, breakEnd + 1);
assert.equal(golbl.textContent, "Speak", "Isolated <break /> selection must not activate Speak selection");
assert.equal(String(count.textContent), String(totalWithoutBreak));

go.click();
await flush(15);
assert.equal(env.playCalls.length, 1);
assert.equal(env.playCalls[0].text, scriptWithBreak, "Break-only selection must fall back to full script");
env.getLastPb().emit("chunk", { index: 0, total: 1, norm: "पहिलो वाक्य। दोस्रो वाक्य।", bufferingComplete: true });
env.getLastPb().emit("state", { state: "ended", bufferingComplete: true });
await flush(10);
assert.equal(env.historyAdded.length, 1, "Full-script synthesis must be saved to SakhiyaHistory");

// 3. Pointer-down snapshot retention survives blur/selection collapse before click
const secondSentence = "दोस्रो वाक्य।";
const secondStart = scriptWithBreak.indexOf(secondSentence);
selectRange(secondStart, secondStart + secondSentence.length);
assert.equal(golbl.textContent, "Speak selection");

// Pointer down on #go snapshots selection, then browser blurs/collapses #text before click
go.dispatchEvent(new env.sandbox.Event("pointerdown"));
env.document.activeElement = go;
ta.setSelectionRange(0, 0);
env.document.dispatchEvent(new env.sandbox.Event("selectionchange"));
go.click();
await flush(15);

assert.equal(env.playCalls.length, 2);
assert.equal(env.playCalls[1].text, secondSentence, "Pointer-down snapshot must synthesize only the highlighted slice");

const partialPb = env.getLastPb();
partialPb.emit("start");
// Unchanged normalized output for the selected slice hides #devaPreview
partialPb.emit("chunk", { index: 0, total: 1, norm: secondSentence, bufferingComplete: true });
assert.equal(preview.hidden, true, "#devaPreview must hide when normalized output matches the selected slice");
assert.match(playerMeta.textContent, /^Selection: /, "#playerMeta must be prefixed with Selection: during partial playback");

// Partial audition must NOT be saved to SakhiyaHistory
await flush(10);
assert.equal(env.historyAdded.length, 1, "Partial selection audition must NOT add entries to SakhiyaHistory");

// Export through #exportSplit still works for the partial clip
assert.equal(exportSplit.hidden, false, "#exportSplit must remain visible for partial clip");
assert.equal(dl.disabled, false, "#dl must be enabled once partial clip finishes buffering");
dl.click();
await flush(10);
assert.equal(env.downloads.length, 1, "Exporting partial clip must trigger download");

// 4. Stop behavior unchanged when clicking #go while playing
assert.equal(partialPb.playing, true);
const prevStops = env.getStopCount();
go.click();
await flush(5);
assert.equal(env.getStopCount(), prevStops + 1, "Clicking #go while playing must call stopPlayback immediately");
assert.equal(partialPb.playing, false);

// 5. #devaPreview shows normalized text when it differs from the selected slice (e.g. Romanized Nepali)
const romanDraft = "पहिलो वाक्य। namaste sathi।";
ta.value = romanDraft;
ta.dispatchEvent(new env.sandbox.Event("input"));
const romanSlice = "namaste sathi";
const rStart = romanDraft.indexOf(romanSlice);
selectRange(rStart, rStart + romanSlice.length);

// Ctrl+Enter synthesizes active selection
env.document.dispatchEvent({
  type: "keydown",
  ctrlKey: true,
  metaKey: false,
  shiftKey: false,
  key: "Enter",
  preventDefault() {},
});
await flush(15);
assert.equal(env.playCalls.length, 3);
assert.equal(env.playCalls[2].text, romanSlice, "Ctrl+Enter must synthesize active selection");
env.getLastPb().emit("chunk", { index: 0, total: 1, norm: "नमस्ते साथी", bufferingComplete: true });
assert.equal(preview.hidden, false, "#devaPreview must show when normalized slice differs from selected slice");
assert.equal(previewText.textContent, "नमस्ते साथी");
env.getLastPb().stop();
await flush(10);
assert.equal(env.historyAdded.length, 1, "Ctrl+Enter partial audition must not save to SakhiyaHistory");

// 6. Ctrl+Shift+Enter forces full-script synthesis even while a selection is active, and saves to SakhiyaHistory
selectRange(rStart, rStart + romanSlice.length);
assert.equal(golbl.textContent, "Speak selection");
env.document.dispatchEvent({
  type: "keydown",
  ctrlKey: true,
  metaKey: false,
  shiftKey: true,
  key: "Enter",
  preventDefault() {},
});
await flush(15);
assert.equal(env.playCalls.length, 4);
assert.equal(env.playCalls[3].text, romanDraft, "Ctrl+Shift+Enter must synthesize full script even with active selection");
env.getLastPb().emit("chunk", { index: 0, total: 1, norm: "पहिलो वाक्य। नमस्ते साथी।", bufferingComplete: true });
assert.doesNotMatch(playerMeta.textContent, /^Selection: /, "Full-script override must not show Selection: prefix");
await flush(10);
assert.equal(env.historyAdded.length, 2, "Ctrl+Shift+Enter full-script synthesis must save to SakhiyaHistory");
assert.equal(env.historyAdded[1].text, romanDraft);
env.getLastPb().stop();
await flush(5);

// Also verify Cmd+Shift+Enter (macOS)
selectRange(rStart, rStart + romanSlice.length);
env.document.dispatchEvent({
  type: "keydown",
  ctrlKey: false,
  metaKey: true,
  shiftKey: true,
  key: "Enter",
  preventDefault() {},
});
await flush(15);
assert.equal(env.playCalls.length, 5);
assert.equal(env.playCalls[4].text, romanDraft, "Cmd+Shift+Enter must synthesize full script");
env.getLastPb().stop();
await flush(5);

// 7. updateLangNotice scopes to selected slice on English voice
env.selectTier("sakhiya-laya-en", { preserveText: true });
const bilingualDraft = "नमस्ते! Hello world from Studio.";
ta.value = bilingualDraft;
ta.setSelectionRange(0, 0);
ta.dispatchEvent(new env.sandbox.Event("input"));
assert.equal(langNotice.hidden, false, "#langNotice must show for bilingual draft with Devanagari on English voice");

const enPhrase = "Hello world from Studio.";
const enStart = bilingualDraft.indexOf(enPhrase);
selectRange(enStart, enStart + enPhrase.length);
assert.equal(langNotice.hidden, true, "#langNotice must hide when highlighting English words in a bilingual draft");

go.click();
await flush(15);
assert.equal(env.playCalls.length, 6);
assert.equal(env.playCalls[5].text, enPhrase, "Highlighting English words on English voice must synthesize cleanly");
env.getLastPb().stop();
await flush(5);

// Highlighting Devanagari words on English voice keeps #langNotice visible and blocks synthesis
selectRange(0, "नमस्ते!".length);
assert.equal(langNotice.hidden, false, "#langNotice must show when highlighting Devanagari on English voice");
go.click();
await flush(10);
assert.equal(env.playCalls.length, 6, "Devanagari-only selection on English voice must not invoke voice.play");

console.log("PASS: Studio selection-aware Speak, pointer-down snapshot, Ctrl+Shift+Enter override, scoped preview/langNotice, export, and history exclusion tests succeeded.");
