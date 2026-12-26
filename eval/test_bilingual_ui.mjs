#!/usr/bin/env node
// Verify unified bilingual behavior in Studio (docs/app.js + docs/studio.js):
// - Both bilingual voices stay active when clicking Nepali, English, or Bilingual presets.
// - Clicking a Bilingual preset from a monolingual voice routes to the last-used bilingual voice (default sakhiya-laya-bi).
// - Switching from sakhiya-laya-en (with an English preset) to a bilingual voice preserves the English text and sets valid BCP 47 lang.
// - Bilingual placeholder is shown and #devaPreviewLabel displays "Normalized text" with valid BCP 47 lang on #devaPreviewText.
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

async function flush(turns = 10) {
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
    this._listeners = new Map();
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
  addEventListener(type, fn) {
    if (!this._listeners.has(type)) this._listeners.set(type, []);
    this._listeners.get(type).push(fn);
  }
  dispatchEvent(ev) {
    const type = ev.type;
    if (type === "input" && typeof this.oninput === "function") this.oninput(ev);
    for (const fn of (this._listeners.get(type) || [])) fn(ev);
  }
  querySelector(sel) {
    if (sel === "input" || sel === "button" || sel === "summary" || sel === ".ms" || sel === "[data-try]") {
      return this.children[0] || new MockElement("span");
    }
    return null;
  }
  closest() { return null; }
  click() {
    if (typeof this.onclick === "function") this.onclick({ target: this, preventDefault() {} });
  }
}

function createStudioEnv() {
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
    const el = new MockElement(id === "text" ? "textarea" : id === "exportFmt" ? "select" : "div");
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

  const document = {
    createElement: tag => {
      const e = new MockElement(tag);
      if (tag === "div") {
        // Slider rows add input elements
      }
      return e;
    },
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
      return null;
    },
    querySelectorAll() { return []; },
    addEventListener() {},
    body: new MockElement("body"),
  };

  let lastPb = null;
  const mockVoice = {
    _disposed: false,
    info: { loadMs: 10 },
    async switchModel() { return mockVoice; },
    play(text, opts) {
      const handlers = new Map();
      const pb = {
        playing: true,
        paused: false,
        currentTime: 0,
        duration: 1,
        bufferedDuration: 1,
        estimatedDuration: 1,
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
          for (const fn of (handlers.get(ev) || [])) fn(payload);
        },
        stop() { pb.playing = false; },
        cancel() { pb.playing = false; },
        wavBlob() { return null; },
      };
      lastPb = pb;
      return pb;
    },
  };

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
    URL,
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
        "sakhiya-laya-bi": { label: "Sakhiya Laya Bilingual", lang: "ne-en" },
        "sakhiya-2-lite-bi": { label: "Sakhiya 2 Lite Bilingual", lang: "ne-en" },
      },
      resolveModelUrls: (b, id) => [`${b}models/${id}/`],
      warm() {},
      async load() { return mockVoice; },
    },
    MC: { supported: false },
  };
  sandbox.window = sandbox;
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(APP_JS, sandbox, { filename: "docs/app.js" });
  vm.runInContext(STUDIO_JS, sandbox, { filename: "docs/studio.js" });
  const getTier = () => vm.runInContext("st.tier", sandbox);
  return { sandbox, byId, getLastPb: () => lastPb, getTier };
}

const { sandbox, byId, getLastPb, getTier } = createStudioEnv();
await flush(20);

const presetButtons = byId.get("#presets").children;
const ta = byId.get("#text");

const nePresetIdx = 0;
const enPresetIdx = presetButtons.findIndex(b => b.innerHTML.includes("English · Greeting"));
const biPresetIdx = presetButtons.findIndex(b => b.innerHTML.includes("Bilingual ·"));
assert.ok(enPresetIdx >= 0, "Expected an English preset button");
assert.ok(biPresetIdx >= 0, "Expected at least one Bilingual preset button");
assert.ok(
  presetButtons.filter(b => b.innerHTML.includes("Bilingual ·")).length >= 2,
  "Expected at least two Bilingual preset buttons"
);

// 1. Clicking a Bilingual preset while on Nepali default routes to sakhiya-laya-bi
assert.equal(getTier(), "sakhiya-laya");
presetButtons[biPresetIdx].click();
assert.equal(getTier(), "sakhiya-laya-bi", "Clicking Bilingual preset from Nepali voice must select sakhiya-laya-bi");
assert.notEqual(ta.lang, "ne-en", "#text must never emit invalid BCP 47 lang='ne-en'");
assert.equal(ta.lang, "ne", "Mixed Devanagari+English preset must set valid BCP 47 lang='ne'");
assert.match(ta.placeholder, /English/i, "Bilingual voice must show a bilingual placeholder");

// 2. Both bilingual voices stay active across Nepali, English, and Bilingual preset clicks
for (const biId of ["sakhiya-laya-bi", "sakhiya-2-lite-bi"]) {
  sandbox.selectTier(biId);
  assert.equal(getTier(), biId);

  presetButtons[nePresetIdx].click();
  assert.equal(getTier(), biId, `${biId} must remain active on Nepali preset click`);
  assert.equal(ta.lang, "ne");

  presetButtons[enPresetIdx].click();
  assert.equal(getTier(), biId, `${biId} must remain active on English preset click`);
  assert.equal(ta.lang, "en", "English preset with bilingual voice must set valid BCP 47 lang='en'");

  presetButtons[biPresetIdx].click();
  assert.equal(getTier(), biId, `${biId} must remain active on Bilingual preset click`);
  assert.notEqual(ta.lang, "ne-en");
}

// 3. Remembered bilingual voice (sakhiya-2-lite-bi) is restored when clicking Bilingual preset from a monolingual voice
sandbox.selectTier("sakhiya-laya");
assert.equal(getTier(), "sakhiya-laya");
presetButtons[biPresetIdx].click();
assert.equal(getTier(), "sakhiya-2-lite-bi", "Bilingual preset should route to the last-used bilingual voice");

// 4. Switching from sakhiya-laya-en with an English preset to either bilingual voice preserves the English preset
for (const biId of ["sakhiya-laya-bi", "sakhiya-2-lite-bi"]) {
  sandbox.selectTier("sakhiya-laya-en");
  presetButtons[enPresetIdx].click();
  const enText = ta.value;
  assert.ok(enText.includes("Sakhiya Laya"), "English preset must be loaded");

  sandbox.selectTier(biId);
  assert.equal(ta.value, enText, `Switching from sakhiya-laya-en to ${biId} must preserve the active English preset`);
  assert.equal(ta.lang, "en", `Switching to ${biId} with English text must set valid BCP 47 lang='en'`);
}

// 5. Synthesizing with either bilingual voice sets #devaPreviewLabel to "Normalized text" and valid BCP 47 lang on #devaPreviewText
for (const biId of ["sakhiya-laya-bi", "sakhiya-2-lite-bi"]) {
  sandbox.selectTier(biId);
  presetButtons[biPresetIdx].click();
  await byId.get("#go").onclick();
  assert.equal(byId.get("#devaPreviewLabel").textContent, "Normalized text", `${biId} must show "Normalized text" in #devaPreviewLabel`);
  assert.notEqual(byId.get("#devaPreviewText").lang, "ne-en", "#devaPreviewText must never have lang='ne-en'");
  assert.ok(["ne", "en"].includes(byId.get("#devaPreviewText").lang), "#devaPreviewText must have a valid BCP 47 lang");
  const pb = getLastPb();
  if (pb) pb.stop();
}

console.log("PASS: Studio bilingual capability, preset routing, BCP 47 lang, and preview tests succeeded.");
