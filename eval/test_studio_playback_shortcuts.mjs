#!/usr/bin/env node
// Automated DOM regression tests for Studio skip buttons (±5s),
// focus-guarded playback keyboard shortcuts (Space, ArrowLeft, ArrowRight),
// and the keyboard shortcuts help dialog (?, Escape).
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DOCS = path.resolve(__dirname, "..", "docs");
const APP_JS = fs.readFileSync(path.join(DOCS, "app.js"), "utf-8");
const STUDIO_JS = fs.readFileSync(path.join(DOCS, "studio.js"), "utf-8");
const INDEX_HTML = fs.readFileSync(path.join(DOCS, "index.html"), "utf-8");
const M3E_CSS = fs.readFileSync(path.join(DOCS, "m3e.css"), "utf-8");
const WORKSPACE_CSS = fs.readFileSync(path.join(DOCS, "styles", "workspace.css"), "utf-8");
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
    this.isContentEditable = false;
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
    this.focusCount = 0;
    this._listeners = new Map();
  }
  get lastElementChild() { return this.children[this.children.length - 1] || null; }
  get lastChild() { return this.children[this.children.length - 1] || this; }
  setAttribute(k, v) { this.attributes[k] = String(v); }
  getAttribute(k) { return this.attributes[k] ?? null; }
  removeAttribute(k) { delete this.attributes[k]; }
  focus() {
    this.focusCount++;
    if (this._doc) this._doc.activeElement = this;
  }
  remove() {}
  setSelectionRange(start, end) {
    this.selectionStart = start;
    this.selectionEnd = end;
  }
  contains(node) { return node === this || this.children.some(c => c.contains(node)); }
  appendChild(child) { child.parentElement = this; child._doc = this._doc; this.children.push(child); return child; }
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
    if (type === "click" && typeof this.onclick === "function") this.onclick(ev);
    if (type === "input" && typeof this.oninput === "function") this.oninput(ev);
    if (type === "change" && typeof this.onchange === "function") this.onchange(ev);
    for (const fn of [...(this._listeners.get(type) || [])]) fn(ev);
  }
  querySelector(sel) {
    if (sel === "summary") return this.children.find(c => c.tagName === "SUMMARY") || null;
    if (sel === ".ms") return this.children.find(c => c.className.includes("ms")) || this.children[0] || new MockElement("span");
    if (sel === "input" || sel === "button" || sel === "[data-try]") {
      return this.children[0] || new MockElement("span");
    }
    return null;
  }
  querySelectorAll() { return []; }
  closest(sel) {
    const matches = (el) => {
      if (sel === '[role="tablist"]') return el.getAttribute("role") === "tablist";
      if (sel === '[role="slider"]') return el.getAttribute("role") === "slider";
      if (sel === 'button,summary') return el.tagName === "BUTTON" || el.tagName === "SUMMARY";
      if (sel === '[contenteditable]:not([contenteditable="false"])') {
        const ce = el.getAttribute("contenteditable");
        return Boolean(el.isContentEditable || (ce !== null && ce !== "false"));
      }
      return false;
    };
    if (matches(this)) return this;
    return this.parentElement ? this.parentElement.closest(sel) : null;
  }
  click() {
    if (this.disabled) return;
    const ev = { type: "click", target: this, preventDefault() {} };
    this.dispatchEvent(ev);
  }
}

function createStudioEnv() {
  const byId = new Map();
  const docListeners = new Map();
  const playCalls = [];
  let lastPb = null;

  const document = {
    activeElement: null,
    createElement: tag => {
      const e = new MockElement(tag);
      e._doc = document;
      return e;
    },
    querySelector(sel) {
      if (sel === "#go .ms") return byId.get("#go").children[0];
      if (byId.has(sel)) return byId.get(sel);
      if (sel.startsWith("#r_") || sel.startsWith("#v_")) {
        if (!byId.has(sel)) {
          const e = new MockElement(sel.startsWith("#r_") ? "input" : "b");
          e._doc = document;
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
  document.body._doc = document;
  document.activeElement = document.body;

  const tagById = {
    text: "textarea",
    exportFmt: "select",
    dictLang: "select",
    historyVoiceFilter: "select",
    historyExportFmt: "select",
    voiceSearch: "input",
    dictFrom: "input",
    dictTo: "input",
    historySearch: "input",
    playerScrub: "input",
    playerToggle: "button",
    playerSkipBack: "button",
    playerSkipFwd: "button",
    playerReplay: "button",
    shortcutHelpBtn: "button",
    shortcutHelpClose: "button",
    go: "button",
    breakMenu: "details",
    speakerMenu: "details",
  };

  const ids = [
    "text", "count", "presets", "clearText", "langNotice", "langNoticeText",
    "switchNeVoice", "tryEnExample", "msg", "go", "golbl", "mdl", "rtf",
    "loadWave", "player", "playerToggle", "playerSkipBack", "playerSkipFwd",
    "playerReplay", "playerWave", "playerScrub", "playerTime", "playerMeta",
    "shortcutHelpBtn", "shortcutHelp", "shortcutHelpClose",
    "exportSplit", "dl", "dlLbl", "exportFmt", "devaPreview", "devaPreviewLabel",
    "devaPreviewText", "tabSettings", "tabDictionary", "tabHistory",
    "settingsPanel", "dictionaryPanel", "historyPanel", "historyCount",
    "historyNotice", "historyList", "historyUsage", "clearHistory", "voiceMenu",
    "voiceShape", "voiceName", "voiceMeta", "tiers", "primarySliders",
    "controlHint", "reset", "modelList", "storage", "storageTotal", "clearModels",
    "studio", "voiceSearch", "dictFrom", "dictTo", "dictLang", "historySearch",
    "historyVoiceFilter", "historyExportFmt", "breakMenu", "speakerMenu",
  ];
  for (const id of ids) {
    const el = new MockElement(tagById[id] || "div");
    el.id = id;
    el._doc = document;
    if (id === "mdl" || id === "rtf") el.appendChild(document.createElement("i"));
    if (id === "go" || id === "playerToggle") {
      const icon = document.createElement("span");
      icon.className = "ms i-play_arrow";
      el.appendChild(icon);
    }
    if (id === "breakMenu" || id === "speakerMenu") {
      const sum = document.createElement("summary");
      el.appendChild(sum);
    }
    if (id === "exportFmt") el.value = "wav";
    if (id === "player" || id === "shortcutHelp") el.hidden = true;
    if (id === "playerSkipBack" || id === "playerSkipFwd") el.disabled = true;
    if (id === "shortcutHelpBtn") el.setAttribute("aria-expanded", "false");
    byId.set("#" + id, el);
  }
  const countWrap = document.createElement("span");
  countWrap.title = "Characters";
  countWrap.appendChild(byId.get("#count"));
  byId.get("#studio").classList.add("on");
  const examplesMenu = document.createElement("details");
  examplesMenu.className = "examples";
  byId.set(".examples", examplesMenu);

  const mockVoice = {
    _disposed: false,
    info: { loadMs: 10 },
    async switchModel() { return mockVoice; },
    play(text, opts) {
      playCalls.push({ text, opts });
      const handlers = new Map();
      const pb = {
        text,
        playing: true,
        paused: false,
        currentTime: 6.0,
        duration: 12.0,
        bufferedDuration: 12.0,
        estimatedDuration: 12.0,
        bufferedChunks: 2,
        totalChunks: 2,
        currentChunkIndex: 0,
        synthesizing: false,
        bufferingComplete: true,
        seekCalls: [],
        pauseCalls: 0,
        resumeCalls: 0,
        replayCalls: 0,
        on(ev, fn) {
          if (!handlers.has(ev)) handlers.set(ev, []);
          handlers.get(ev).push(fn);
          return pb;
        },
        emit(ev, payload) {
          for (const fn of [...(handlers.get(ev) || [])]) fn(payload);
        },
        pause() {
          pb.pauseCalls++;
          pb.playing = false;
          pb.paused = true;
          pb.emit("state", { state: "paused", bufferingComplete: pb.bufferingComplete });
        },
        resume() {
          pb.resumeCalls++;
          pb.playing = true;
          pb.paused = false;
          pb.emit("state", { state: "playing", bufferingComplete: pb.bufferingComplete });
        },
        replay() {
          pb.replayCalls++;
          pb.currentTime = 0;
          pb.playing = true;
          pb.paused = false;
          pb.emit("state", { state: "playing", bufferingComplete: pb.bufferingComplete });
        },
        seek(sec) {
          const clamped = Math.max(0, Math.min(pb.bufferedDuration, Number(sec) || 0));
          pb.seekCalls.push(sec);
          pb.currentTime = clamped;
          pb.emit("state", { state: pb.playing ? "playing" : "paused", bufferingComplete: pb.bufferingComplete });
        },
        stop() {
          pb.playing = false;
          pb.paused = false;
        },
        cancel() {
          pb.playing = false;
          pb.paused = false;
          pb.synthesizing = false;
        },
        wavBlob() { return new Blob([new Uint8Array([82, 73, 70, 70])], { type: "audio/wav" }); },
      };
      lastPb = pb;
      setImmediate(() => {
        pb.emit("start", {});
        pb.emit("chunk", { index: 0, total: 2, norm: text, bufferingComplete: true });
      });
      return pb;
    },
  };

  const sandbox = {
    console, Math, Map, Set, Promise, Number, String, Array, Object, Boolean, Date, RegExp, Error,
    Uint8Array, Blob, isFinite, parseFloat, parseInt, queueMicrotask,
    URL: Object.assign(class MockURL extends URL {}, { createObjectURL: () => "blob:mock", revokeObjectURL: () => {} }),
    document,
    location: { hash: "#studio", href: "https://example.test/#studio" },
    localStorage: { _m: new Map(), getItem(k) { return this._m.get(k) ?? null; }, setItem(k, v) { this._m.set(k, String(v)); }, removeItem(k) { this._m.delete(k); } },
    history: { replaceState() {} },
    navigator: { storage: null },
    fetch: async url => {
      if (String(url).includes("tiers.json")) return { ok: true, async json() { return structuredClone(TIERS_JSON); } };
      return { ok: true, async json() { return {}; } };
    },
    requestAnimationFrame: () => 1,
    cancelAnimationFrame: () => {},
    performance: { now: () => 0 },
    setTimeout: (fn) => { fn(); return 1; },
    clearTimeout: () => {},
    Sakhiya: {
      models: Object.fromEntries(TIERS_JSON.tiers.map(t => [t.id, { bytes: t.int8_bytes, label: t.label, lang: t.lang }])),
      async load() { return mockVoice; },
      parseBreaks: (s) => [{ type: "text", text: String(s || "") }],
      parseVoiceSegments: (s) => [{ type: "text", text: String(s || ""), voice: null }],
    },
    SakhiyaHistory: null,
    SakhiyaDictionary: null,
    M3E: { sync() {} },
    addEventListener: () => {},
    removeEventListener: () => {},
  };
  sandbox.window = sandbox;
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(APP_JS, sandbox, { filename: "app.js" });
  vm.runInContext(STUDIO_JS, sandbox, { filename: "studio.js" });

  function dispatchKey({ key, code = "", ctrlKey = false, metaKey = false, altKey = false, shiftKey = false, target = document.activeElement }) {
    let prevented = false;
    const ev = {
      type: "keydown",
      key,
      code,
      ctrlKey,
      metaKey,
      altKey,
      shiftKey,
      target,
      preventDefault() { prevented = true; },
    };
    document.dispatchEvent(ev);
    return { prevented, ev };
  }

  return {
    document,
    byId,
    playCalls,
    getLastPb: () => lastPb,
    dispatchKey,
  };
}

// 1. Initial state before any playback
{
  const env = createStudioEnv();
  await flush(12);
  const skipBack = env.byId.get("#playerSkipBack");
  const skipFwd = env.byId.get("#playerSkipFwd");
  const shortcutHelp = env.byId.get("#shortcutHelp");
  const shortcutHelpBtn = env.byId.get("#shortcutHelpBtn");
  const shortcutHelpClose = env.byId.get("#shortcutHelpClose");

  assert.equal(skipBack.disabled, true, "Skip back must be disabled when activePb is absent");
  assert.equal(skipFwd.disabled, true, "Skip forward must be disabled when activePb is absent");
  assert.equal(shortcutHelp.hidden, true, "Shortcut help dialog must start hidden");
  assert.equal(shortcutHelpBtn.getAttribute("aria-expanded"), "false");

  // Playback keys are ignored while #player is hidden / activePb is null
  assert.equal(env.dispatchKey({ key: " ", code: "Space" }).prevented, false, "Space must be ignored when player is hidden");
  assert.equal(env.dispatchKey({ key: "ArrowLeft" }).prevented, false, "ArrowLeft must be ignored when player is hidden");
  assert.equal(env.dispatchKey({ key: "ArrowRight" }).prevented, false, "ArrowRight must be ignored when player is hidden");

  // `?` opens shortcut help even before playback starts, and Escape closes + restores focus
  const openRes = env.dispatchKey({ key: "?", shiftKey: true });
  assert.equal(openRes.prevented, true, "`?` must preventDefault when opening shortcut help");
  assert.equal(shortcutHelp.hidden, false, "`?` must open #shortcutHelp");
  assert.equal(shortcutHelpBtn.getAttribute("aria-expanded"), "true");
  assert.equal(env.document.activeElement, shortcutHelpClose, "Opening #shortcutHelp should focus close button");

  const escRes = env.dispatchKey({ key: "Escape" });
  assert.equal(escRes.prevented, true, "Escape must preventDefault when closing #shortcutHelp");
  assert.equal(shortcutHelp.hidden, true, "Escape must close #shortcutHelp");
  assert.equal(shortcutHelpBtn.getAttribute("aria-expanded"), "false");
  assert.equal(env.document.activeElement, shortcutHelpBtn, "Closing #shortcutHelp with Escape must restore focus to #shortcutHelpBtn");

  // `?` toggles open and closed (even while focus is on #shortcutHelpClose button)
  env.dispatchKey({ key: "?", shiftKey: true });
  assert.equal(shortcutHelp.hidden, false);
  env.dispatchKey({ key: "?", shiftKey: true });
  assert.equal(shortcutHelp.hidden, true, "Pressing `?` again must close #shortcutHelp");
  assert.equal(env.document.activeElement, shortcutHelpBtn, "Closing #shortcutHelp with `?` must restore focus");

  // Clicking #shortcutHelpBtn, backdrop, and #shortcutHelpClose
  shortcutHelpBtn.click();
  assert.equal(shortcutHelp.hidden, false);
  shortcutHelp.dispatchEvent({ type: "click", target: shortcutHelp });
  assert.equal(shortcutHelp.hidden, true, "Clicking backdrop must close #shortcutHelp");
  assert.equal(env.document.activeElement, shortcutHelpBtn);

  shortcutHelpBtn.click();
  assert.equal(shortcutHelp.hidden, false);
  shortcutHelpClose.click();
  assert.equal(shortcutHelp.hidden, true, "Clicking close button must close #shortcutHelp");
  assert.equal(env.document.activeElement, shortcutHelpBtn);
}

// 2. Skip buttons (±5s), clamping on short/streaming audio, and Space / ArrowLeft / ArrowRight playback keys
{
  const env = createStudioEnv();
  await flush(12);
  const ta = env.byId.get("#text");
  ta.value = "नमस्ते संसार";
  env.byId.get("#go").click();
  await flush(12);

  const pb = env.getLastPb();
  assert.ok(pb, "Playback should be active");
  const player = env.byId.get("#player");
  const skipBack = env.byId.get("#playerSkipBack");
  const skipFwd = env.byId.get("#playerSkipFwd");
  const timeEl = env.byId.get("#playerTime");
  const scrub = env.byId.get("#playerScrub");

  assert.equal(player.hidden, false, "Player must be visible");
  assert.equal(skipBack.disabled, false, "Skip back must be enabled during playback");
  assert.equal(skipFwd.disabled, false, "Skip forward must be enabled during playback");

  // Starting at 6.0s / 12.0s: click -5s -> 1.0s
  skipBack.click();
  assert.equal(pb.currentTime, 1.0);
  assert.equal(timeEl.textContent, "0:01 / 0:12");
  assert.equal(scrub.getAttribute("aria-valuetext"), "0:01 of 0:12");

  // Click -5s again -> clamped at 0.0s
  skipBack.click();
  assert.equal(pb.currentTime, 0.0);
  assert.equal(timeEl.textContent, "0:00 / 0:12");

  // Click +5s -> 5.0s
  skipFwd.click();
  assert.equal(pb.currentTime, 5.0);
  assert.equal(timeEl.textContent, "0:05 / 0:12");

  // Simulate streaming partial buffer (bufferedDuration = 7.5s, estimatedDuration = 12.0s)
  pb.bufferedDuration = 7.5;
  pb.estimatedDuration = 12.0;
  pb.bufferingComplete = false;
  pb.synthesizing = true;
  skipFwd.click();
  assert.equal(pb.currentTime, 7.5, "Skip forward must clamp to bufferedDuration while streaming");
  assert.equal(pb.seekCalls.at(-1), 7.5);

  // Restore full buffer and test keyboard shortcuts with focus on BODY
  pb.bufferedDuration = 12.0;
  pb.currentTime = 6.0;
  env.document.activeElement = env.document.body;

  // ArrowLeft -> 1.0s
  const leftRes = env.dispatchKey({ key: "ArrowLeft" });
  assert.equal(leftRes.prevented, true);
  assert.equal(pb.currentTime, 1.0);

  // ArrowRight -> 6.0s
  const rightRes = env.dispatchKey({ key: "ArrowRight" });
  assert.equal(rightRes.prevented, true);
  assert.equal(pb.currentTime, 6.0);

  // Space -> pause, then Space -> resume
  assert.equal(pb.playing, true);
  const pauseRes = env.dispatchKey({ key: " ", code: "Space" });
  assert.equal(pauseRes.prevented, true);
  assert.equal(pb.playing, false);
  assert.equal(pb.paused, true);
  assert.equal(pb.pauseCalls, 1);

  const resumeRes = env.dispatchKey({ key: " ", code: "Space" });
  assert.equal(resumeRes.prevented, true);
  assert.equal(pb.playing, true);
  assert.equal(pb.resumeCalls, 1);

  // While #shortcutHelp is open, Space / ArrowLeft / ArrowRight do NOT control playback
  env.dispatchKey({ key: "?", shiftKey: true });
  assert.equal(env.byId.get("#shortcutHelp").hidden, false);
  const timeBeforeHelp = pb.currentTime;
  const pausesBeforeHelp = pb.pauseCalls;
  env.document.activeElement = env.document.body;
  assert.equal(env.dispatchKey({ key: " ", code: "Space" }).prevented, false);
  assert.equal(env.dispatchKey({ key: "ArrowLeft" }).prevented, false);
  assert.equal(env.dispatchKey({ key: "ArrowRight" }).prevented, false);
  assert.equal(pb.currentTime, timeBeforeHelp);
  assert.equal(pb.pauseCalls, pausesBeforeHelp);
  env.dispatchKey({ key: "Escape" });
  assert.equal(env.byId.get("#shortcutHelp").hidden, true);

  // Playback error clears activePb and re-disables skip buttons
  pb.emit("error", new Error("boom"));
  assert.equal(skipBack.disabled, true, "Skip back must be disabled after playback error");
  assert.equal(skipFwd.disabled, true, "Skip forward must be disabled after playback error");
}

// 3. Focus guards, modifier guards, hidden Studio guard, and existing shortcut non-regression
{
  const env = createStudioEnv();
  await flush(12);
  const ta = env.byId.get("#text");
  ta.value = "नमस्ते";
  env.byId.get("#go").click();
  await flush(12);

  const pb = env.getLastPb();
  pb.currentTime = 6.0;

  const editableElements = [
    env.byId.get("#text"),
    env.byId.get("#voiceSearch"),
    env.byId.get("#dictFrom"),
    env.byId.get("#dictTo"),
    env.byId.get("#historySearch"),
    env.byId.get("#playerScrub"),
    env.byId.get("#exportFmt"),
    env.byId.get("#dictLang"),
  ];
  const ceDiv = env.document.createElement("div");
  ceDiv.setAttribute("contenteditable", "true");
  ceDiv.isContentEditable = true;
  editableElements.push(ceDiv);

  for (const el of editableElements) {
    env.document.activeElement = el;
    const t0 = pb.currentTime;
    const p0 = pb.pauseCalls;
    assert.equal(env.dispatchKey({ key: " ", code: "Space", target: el }).prevented, false, `Space ignored in ${el.id || el.tagName}`);
    assert.equal(env.dispatchKey({ key: "ArrowLeft", target: el }).prevented, false, `ArrowLeft ignored in ${el.id || el.tagName}`);
    assert.equal(env.dispatchKey({ key: "ArrowRight", target: el }).prevented, false, `ArrowRight ignored in ${el.id || el.tagName}`);
    assert.equal(env.dispatchKey({ key: "?", shiftKey: true, target: el }).prevented, false, `? ignored in ${el.id || el.tagName}`);
    assert.equal(pb.currentTime, t0);
    assert.equal(pb.pauseCalls, p0);
    assert.equal(env.byId.get("#shortcutHelp").hidden, true);
  }

  // [role="tablist"] and [role="slider"] guards
  const tablist = env.document.createElement("div");
  tablist.setAttribute("role", "tablist");
  const tabBtn = env.document.createElement("button");
  tablist.appendChild(tabBtn);

  const slider = env.document.createElement("div");
  slider.setAttribute("role", "slider");

  for (const el of [tabBtn, slider]) {
    env.document.activeElement = el;
    assert.equal(env.dispatchKey({ key: " ", code: "Space", target: el }).prevented, false);
    assert.equal(env.dispatchKey({ key: "ArrowLeft", target: el }).prevented, false);
    assert.equal(env.dispatchKey({ key: "ArrowRight", target: el }).prevented, false);
    assert.equal(env.dispatchKey({ key: "?", shiftKey: true, target: el }).prevented, false);
  }

  // button / summary guard for Space (but ArrowLeft/ArrowRight still work on regular buttons)
  const plainBtn = env.document.createElement("button");
  const summaryEl = env.document.createElement("summary");
  for (const el of [plainBtn, summaryEl]) {
    env.document.activeElement = el;
    assert.equal(env.dispatchKey({ key: " ", code: "Space", target: el }).prevented, false, `Space ignored on ${el.tagName}`);
  }

  // Modifier key guards
  env.document.activeElement = env.document.body;
  for (const mods of [{ ctrlKey: true }, { metaKey: true }, { altKey: true }]) {
    assert.equal(env.dispatchKey({ key: " ", code: "Space", ...mods }).prevented, false);
    assert.equal(env.dispatchKey({ key: "ArrowLeft", ...mods }).prevented, false);
    assert.equal(env.dispatchKey({ key: "ArrowRight", ...mods }).prevented, false);
    assert.equal(env.dispatchKey({ key: "?", ...mods }).prevented, false);
  }

  // Hidden #studio guard
  env.byId.get("#studio").classList.remove("on");
  assert.equal(env.dispatchKey({ key: " ", code: "Space" }).prevented, false);
  assert.equal(env.dispatchKey({ key: "ArrowLeft" }).prevented, false);
  assert.equal(env.dispatchKey({ key: "ArrowRight" }).prevented, false);
  assert.equal(env.dispatchKey({ key: "?", shiftKey: true }).prevented, false);
  assert.equal(env.byId.get("#shortcutHelp").hidden, true);
  env.byId.get("#studio").classList.add("on");

  // Existing Escape handling on breakMenu / speakerMenu still works when #shortcutHelp is closed
  const breakMenu = env.byId.get("#breakMenu");
  const speakerMenu = env.byId.get("#speakerMenu");
  breakMenu.open = true;
  speakerMenu.open = true;
  env.dispatchKey({ key: "Escape" });
  assert.equal(breakMenu.open, false, "Escape must still close #breakMenu");
  assert.equal(speakerMenu.open, false, "Escape must still close #speakerMenu");

  // Existing Ctrl+Enter shortcut in app.js still triggers #go
  pb.playing = false;
  const callsBefore = env.playCalls.length;
  env.document.activeElement = ta;
  const speakRes = env.dispatchKey({ key: "Enter", ctrlKey: true, target: ta });
  await flush(12);
  assert.equal(speakRes.prevented, true);
  assert.equal(env.playCalls.length, callsBefore + 1, "Ctrl+Enter must still trigger Speak");
}

// 4. HTML and CSS contract checks
assert.match(INDEX_HTML, /id="playerSkipBack"[^>]*aria-label="Skip back 5 seconds"[^>]*disabled/);
assert.match(INDEX_HTML, /id="playerSkipFwd"[^>]*aria-label="Skip forward 5 seconds"[^>]*disabled/);
assert.match(INDEX_HTML, /id="shortcutHelpBtn"[^>]*aria-controls="shortcutHelp"/);
assert.match(INDEX_HTML, /id="shortcutHelp"[^>]*role="dialog"[^>]*aria-modal="true"[^>]*hidden/);
assert.match(INDEX_HTML, /class="kbd-hint small muted"[^>]*id="studioKbdHint"/);
assert.match(M3E_CSS, /\.i-replay_5\s*\{/);
assert.match(M3E_CSS, /\.i-forward_5\s*\{/);
assert.match(M3E_CSS, /\.i-keyboard\s*\{/);
assert.match(WORKSPACE_CSS, /\.shortcut-backdrop\s*\{/);
assert.match(WORKSPACE_CSS, /\.player-controls\s*\{\s*flex-wrap:\s*wrap;/);

console.log("PASS: Studio skip buttons (±5s), playback keyboard shortcuts, focus guards, and shortcut help dialog regression tests succeeded.");
