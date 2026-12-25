#!/usr/bin/env node
// Regression tests for audio seek ARIA semantics, keyboard scrubbing,
// blind anonymity, duration-aware steps, and mobile touch targets.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DOCS = path.resolve(__dirname, "..", "docs");

const COMPARE_JS = fs.readFileSync(path.join(DOCS, "compare.js"), "utf-8");
const M3E_JS = fs.readFileSync(path.join(DOCS, "m3e.js"), "utf-8");
const STUDIO_JS = fs.readFileSync(path.join(DOCS, "studio.js"), "utf-8");
const INDEX_HTML = fs.readFileSync(path.join(DOCS, "index.html"), "utf-8");
const WORKSPACE_CSS = fs.readFileSync(path.join(DOCS, "styles", "workspace.css"), "utf-8");
const MANIFEST_JSON = JSON.parse(fs.readFileSync(path.join(DOCS, "compare", "manifest.json"), "utf-8"));
const TIERS_JSON = JSON.parse(fs.readFileSync(path.join(DOCS, "tiers.json"), "utf-8"));
const PEAKS_JSON = JSON.parse(fs.readFileSync(path.join(DOCS, "compare", "peaks.json"), "utf-8"));

async function flush(turns = 10) {
  for (let i = 0; i < turns; i++) await new Promise(r => setImmediate(r));
}

class MockClassList {
  constructor(owner) { this._owner = owner; this._set = new Set(); }
  _syncFromClassName(str) { this._set = new Set(String(str || "").split(/\s+/).filter(Boolean)); }
  _syncToClassName() { this._owner._className = [...this._set].join(" "); }
  add(c) { this._set.add(c); this._syncToClassName(); }
  remove(c) { this._set.delete(c); this._syncToClassName(); }
  toggle(c, force) {
    const on = force === undefined ? !this._set.has(c) : Boolean(force);
    if (on) this._set.add(c); else this._set.delete(c);
    this._syncToClassName();
    return on;
  }
  contains(c) { return this._set.has(c); }
}

class MockElement {
  constructor(tag = "div") {
    this.tagName = tag.toUpperCase();
    this._className = "";
    this.classList = new MockClassList(this);
    this._innerHTML = "";
    this.textContent = "";
    this.value = "";
    this.lang = "";
    this.type = "";
    this.hidden = false;
    this.disabled = false;
    this.selected = false;
    this.isConnected = true;
    this.scrollLeft = 0;
    this.offsetLeft = 0;
    this.clientWidth = 200;
    this.dataset = {};
    this.style = {};
    this.attributes = {};
    this.children = [];
    this.parentElement = null;
    this.onclick = null;
    this.onchange = null;
    this.oninput = null;
    this.onkeydown = null;
    this._parts = new Map();
  }
  get className() { return this._className; }
  set className(v) { this._className = String(v || ""); this.classList._syncFromClassName(this._className); }
  get innerHTML() { return this._innerHTML; }
  set innerHTML(v) {
    this._innerHTML = String(v);
    this._parts.clear();
    if (!v) { this.children = []; return; }
    if (this._innerHTML.includes('<span class="ms')) {
      const icon = new MockElement("span");
      icon.className = "ms i-play_arrow";
      this.children = [icon];
    }
    if (this._innerHTML.includes('class="play-btn"')) {
      const playBtn = new MockElement("button");
      playBtn.className = "play-btn";
      const ariaMatch = this._innerHTML.match(/aria-label="([^"]+)"/);
      playBtn.setAttribute("aria-label", ariaMatch ? ariaMatch[1] : "Play");
      const icon = new MockElement("span");
      icon.className = "ms i-play_arrow";
      playBtn.appendChild(icon);

      const track = new MockElement("div");
      track.className = "track";
      track.getBoundingClientRect = () => ({ left: 100, width: 200 });
      const bar = new MockElement("div");
      bar.className = "track-bar";
      const fill = new MockElement("div");
      fill.className = "track-fill";
      bar.appendChild(fill);
      track.appendChild(bar);
      track._parts.set(".track-bar", bar);
      track._parts.set(".track-fill", fill);

      const cur = new MockElement("span");
      cur.className = "t-cur";
      cur.textContent = "0:00";

      this._parts.set(".play-btn", playBtn);
      this._parts.set(".play-btn .ms", icon);
      this._parts.set(".track", track);
      this._parts.set(".track-bar", bar);
      this._parts.set(".track-fill", fill);
      this._parts.set(".t-cur", cur);
    }
  }
  get firstElementChild() { return this.children[0] || null; }
  get lastElementChild() { return this.children[this.children.length - 1] || null; }
  setAttribute(k, v) { this.attributes[k] = String(v); }
  getAttribute(k) { return this.attributes[k] ?? null; }
  hasAttribute(k) { return k in this.attributes; }
  removeAttribute(k) { delete this.attributes[k]; }
  focus() {}
  contains(node) { return node === this || this.children.some(c => c.contains(node)); }
  append(...nodes) { for (const n of nodes) this.appendChild(n); }
  appendChild(child) { child.parentElement = this; this.children.push(child); return child; }
  querySelector(sel) {
    if (this._parts.has(sel)) return this._parts.get(sel);
    if (sel === ".on") return this.children.find(c => c.classList.contains("on")) || null;
    if (sel === ".ms") return this.children.find(c => c.classList.contains("ms")) || null;
    return null;
  }
  querySelectorAll(sel) {
    if (sel === 'button[role="tab"]' || sel === '[role="tab"]') {
      return this.children.filter(c => c.getAttribute("role") === "tab");
    }
    return [];
  }
  click() { if (typeof this.onclick === "function") this.onclick({ target: this }); }
  closest(sel) {
    if (sel === '[role="slider"]' && this.getAttribute("role") === "slider") return this;
    if (sel === '[role="tablist"]' && this.getAttribute("role") === "tablist") return this;
    return this.parentElement ? this.parentElement.closest(sel) : null;
  }
}

function createCompareEnv() {
  const docListeners = new Map();
  let sharedAudio = null;
  class MockAudio {
    constructor() {
      this._src = "";
      this.preload = "";
      this.loop = false;
      this.paused = true;
      this.currentTime = 0;
      this.duration = NaN;
      this._listeners = new Map();
      sharedAudio = this;
    }
    get src() { return this._src; }
    set src(url) { this._src = String(url); this.duration = NaN; this.currentTime = 0; }
    play() { this.paused = false; return Promise.resolve(); }
    pause() { this.paused = true; }
    addEventListener(type, fn, opts) {
      if (!this._listeners.has(type)) this._listeners.set(type, []);
      this._listeners.get(type).push({ fn, once: Boolean(opts && opts.once) });
    }
    removeEventListener(type, fn) {
      const list = this._listeners.get(type);
      if (list) this._listeners.set(type, list.filter(item => item.fn !== fn));
    }
    emit(type) {
      const list = [...(this._listeners.get(type) || [])];
      for (const item of list) {
        if (item.once) this.removeEventListener(type, item.fn);
        item.fn({ type, target: this });
      }
    }
  }

  const byId = new Map();
  function makeBtn(id, label) {
    const b = new MockElement("button");
    b.id = id;
    const i = new MockElement("span"); i.className = "ms";
    const t = new MockElement("span"); t.textContent = label;
    b.append(i, t);
    return b;
  }
  for (const id of [
    "langNe", "langEn", "langBi", "modeAll", "modeDuel", "cats", "sentText",
    "prevSent", "nextSent", "sentCounter", "loopBtn", "viewAll", "grid",
    "viewDuel", "pickerGroup", "pickA", "pickB", "blindBanner", "shuffleBtn",
    "duelCards", "voteA", "voteTie", "voteB", "scoreBox", "kbdPlayHint", "compareStatus",
  ]) {
    const el = new MockElement(id.startsWith("pick") ? "select" : "div");
    el.id = id;
    byId.set("#" + id, el);
  }
  byId.set("#playSeq", makeBtn("playSeq", "Play All"));
  byId.set("#blindBtn", makeBtn("blindBtn", "Blind Test"));

  const document = {
    activeElement: { tagName: "BODY", closest: () => null },
    createElement: tag => new MockElement(tag),
    querySelector: sel => byId.get(sel) || null,
    querySelectorAll(sel) {
      const grid = byId.get("#grid");
      const duel = byId.get("#duelCards");
      if (sel === "#grid .mcard[data-key]") return grid.children.filter(c => c.dataset.key);
      if (sel === "#duelCards .duel-card[data-key]") return duel.children.filter(c => c.dataset.key);
      if (sel === "[data-key]") return [...grid.children, ...duel.children].filter(c => c.dataset.key);
      return [];
    },
    addEventListener(type, fn) {
      if (!docListeners.has(type)) docListeners.set(type, []);
      docListeners.get(type).push(fn);
    },
  };

  let rafCb = null;
  const sandbox = {
    console, Math, Map, Set, Promise, Number, String, Array, Object, Boolean, isFinite, encodeURIComponent,
    Audio: MockAudio,
    fetch: async url => {
      const u = String(url);
      if (u === "compare/manifest.json") return { ok: true, async json() { return structuredClone(MANIFEST_JSON); } };
      if (u === "tiers.json") return { ok: true, async json() { return structuredClone(TIERS_JSON); } };
      if (u.startsWith("compare/peaks.json")) return { ok: true, async json() { return structuredClone(PEAKS_JSON); } };
      throw new Error(`Unexpected fetch: ${u}`);
    },
    document,
    requestAnimationFrame: fn => { rafCb = fn; return 1; },
    cancelAnimationFrame: () => {},
    setTimeout: () => 1,
  };
  sandbox.window = sandbox;
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(COMPARE_JS, sandbox, { filename: "compare.js" });

  return {
    document,
    byId,
    getAudio: () => sharedAudio,
    runRaf: () => { const fn = rafCb; rafCb = null; if (fn) fn(); },
    dispatchDocKey(key, code = "") {
      const ev = { key, code, ctrlKey: false, metaKey: false, altKey: false, preventDefault() {}, target: document.activeElement };
      for (const fn of (docListeners.get("keydown") || [])) fn(ev);
    },
  };
}

// 1. Compare grid sliders: ARIA attributes, keyboard scrubbing, and sentence-arrow guard
{
  const env = createCompareEnv();
  await flush(20);
  const cards = env.byId.get("#grid").children;
  assert.ok(cards.length >= 2);
  const firstCard = cards[0];
  const tr = firstCard.querySelector(".track");
  assert.equal(tr.getAttribute("role"), "slider");
  assert.equal(tr.getAttribute("tabindex"), "0");
  assert.equal(tr.getAttribute("aria-valuemin"), "0");
  assert.equal(tr.getAttribute("aria-valuemax"), "1000");
  assert.equal(tr.getAttribute("aria-valuenow"), "0");
  assert.match(tr.getAttribute("aria-label"), /Sakhiya/i);
  assert.match(tr.getAttribute("aria-valuetext"), /^0:00 of \d+:\d{2}$/);

  // Keyboard scrubbing on an 8s clip
  const audio = env.getAudio();
  firstCard.querySelector(".play-btn").click();
  audio.duration = 8.0;
  audio.currentTime = 0;

  let prevented = false, stopped = false;
  const keyEv = key => ({
    key, ctrlKey: false, metaKey: false, altKey: false,
    preventDefault() { prevented = true; },
    stopPropagation() { stopped = true; },
  });

  // ArrowRight on 8s clip: max(1s, 5% = 0.4s) = 1s => 1/8 = 125
  tr.onkeydown(keyEv("ArrowRight"));
  assert.equal(prevented, true);
  assert.equal(stopped, true);
  assert.ok(Math.abs(audio.currentTime - 1.0) < 1e-6, `Expected 1.0s, got ${audio.currentTime}`);
  assert.equal(tr.getAttribute("aria-valuenow"), "125");
  assert.equal(tr.getAttribute("aria-valuetext"), "0:01 of 0:08");

  // PageUp on 8s clip: max(5s, 20% = 1.6s) = 5s => 6.0s (750)
  tr.onkeydown(keyEv("PageUp"));
  assert.ok(Math.abs(audio.currentTime - 6.0) < 1e-6, `Expected 6.0s, got ${audio.currentTime}`);
  assert.equal(tr.getAttribute("aria-valuenow"), "750");
  assert.equal(tr.getAttribute("aria-valuetext"), "0:06 of 0:08");

  // End jumps to 100%
  tr.onkeydown(keyEv("End"));
  assert.ok(Math.abs(audio.currentTime - 8.0) < 1e-6);
  assert.equal(tr.getAttribute("aria-valuenow"), "1000");
  assert.equal(tr.getAttribute("aria-valuetext"), "0:08 of 0:08");

  // PageDown jumps back by 5s => 3.0s
  tr.onkeydown(keyEv("PageDown"));
  assert.ok(Math.abs(audio.currentTime - 3.0) < 1e-6);
  assert.equal(tr.getAttribute("aria-valuetext"), "0:03 of 0:08");

  // ArrowLeft jumps back by 1s => 2.0s
  tr.onkeydown(keyEv("ArrowLeft"));
  assert.ok(Math.abs(audio.currentTime - 2.0) < 1e-6);
  assert.equal(tr.getAttribute("aria-valuetext"), "0:02 of 0:08");

  // Home jumps to 0%
  tr.onkeydown(keyEv("Home"));
  assert.equal(audio.currentTime, 0);
  assert.equal(tr.getAttribute("aria-valuenow"), "0");
  assert.equal(tr.getAttribute("aria-valuetext"), "0:00 of 0:08");

  // tick() updates aria-valuenow and aria-valuetext
  audio.currentTime = 4.0;
  env.runRaf();
  assert.equal(tr.getAttribute("aria-valuenow"), "500");
  assert.equal(tr.getAttribute("aria-valuetext"), "0:04 of 0:08");

  // Document ArrowRight/ArrowLeft must NOT switch sentence while focus is inside [role="slider"]
  const sentBefore = env.byId.get("#sentCounter").textContent;
  env.document.activeElement = tr;
  env.dispatchDocKey("ArrowRight");
  assert.equal(env.byId.get("#sentCounter").textContent, sentBefore, "ArrowRight inside slider must not switch sentence");
  env.dispatchDocKey("ArrowLeft");
  assert.equal(env.byId.get("#sentCounter").textContent, sentBefore, "ArrowLeft inside slider must not switch sentence");

  // Outside slider, ArrowRight switches sentence normally
  env.document.activeElement = { tagName: "BODY", closest: () => null };
  env.dispatchDocKey("ArrowRight");
  assert.notEqual(env.byId.get("#sentCounter").textContent, sentBefore, "ArrowRight outside slider must switch sentence");

  // Blind test duel mode must preserve anonymity in slider aria-label
  env.byId.get("#modeDuel").click();
  env.byId.get("#blindBtn").click();
  const duelCards = env.byId.get("#duelCards").children;
  assert.equal(duelCards.length, 2);
  const labelA = duelCards[0].querySelector(".track").getAttribute("aria-label");
  const labelB = duelCards[1].querySelector(".track").getAttribute("aria-label");
  assert.equal(labelA, "Candidate A audio position");
  assert.equal(labelB, "Candidate B audio position");
  assert.doesNotMatch(labelA + " " + labelB, /Sakhiya|Laya|Lite|Nano|Femto/i, "Blind slider labels must never leak model names");
}

// 2. <m3-audio> in docs/m3e.js: duration-aware step, derived aria-label, live oninput .time and aria-valuetext
{
  const defined = new Map();
  class FakeHTMLElement extends MockElement {
    constructor() { super("m3-audio"); }
  }
  class FakeAudio {
    constructor(src) {
      this.src = src;
      this.paused = true;
      this.ended = false;
      this.currentTime = 0;
      this.duration = NaN;
      this.readyState = 1;
      this._listeners = new Map();
    }
    addEventListener(e, fn) { if (!this._listeners.has(e)) this._listeners.set(e, []); this._listeners.get(e).push(fn); }
    play() { this.paused = false; return Promise.resolve(); }
    pause() { this.paused = true; }
    load() {}
  }
  const fakeDoc = {
    documentElement: new MockElement("html"),
    createElement: tag => new MockElement(tag),
    createElementNS: (_ns, tag) => new MockElement(tag),
    querySelectorAll: () => [],
    addEventListener: () => {},
  };
  const sandbox = {
    console, Math, String, Number, Object, Array, isFinite,
    matchMedia: () => ({ matches: false }),
    HTMLElement: FakeHTMLElement,
    HTMLInputElement: { prototype: { value: "" } },
    ResizeObserver: class { observe() {} disconnect() {} },
    MutationObserver: class { observe() {} },
    Audio: FakeAudio,
    document: fakeDoc,
    customElements: { define: (name, cls) => defined.set(name, cls) },
    requestAnimationFrame: () => 1,
    cancelAnimationFrame: () => {},
    performance: { now: () => 0 },
    addEventListener: () => {},
    removeEventListener: () => {},
  };
  Object.defineProperty(sandbox.HTMLInputElement.prototype, "value", {
    configurable: true,
    get() { return this._val ?? ""; },
    set(v) { this._val = String(v); },
  });
  vm.createContext(sandbox);
  vm.runInContext(M3E_JS, sandbox, { filename: "m3e.js" });

  const Player = defined.get("m3-audio");
  assert.ok(Player, "m3-audio custom element must be defined");

  // 3.06s clip -> step = ceil(1000 / 3.06) = 327 (>= 1s)
  const p = new Player();
  p.setAttribute("src", "clip.wav");
  p.setAttribute("dur", "3.06");
  p.setAttribute("label", "FLEURS sample 1");
  p.connectedCallback();
  assert.equal(p._btn.getAttribute("aria-label"), "Play FLEURS sample 1");
  assert.equal(p._in.getAttribute("aria-label"), "FLEURS sample 1 audio position");
  assert.equal(p._in.step, "327");
  assert.equal(p._in.getAttribute("aria-valuetext"), "0:00 of 0:03");

  // Simulate keyboard ArrowRight / drag oninput
  p._in.value = 327;
  p._in.oninput();
  assert.equal(p._time.textContent, "0:01 / 0:03");
  assert.equal(p._in.getAttribute("aria-valuetext"), "0:01 of 0:03");

  // 8.7s clip -> step = ceil(1000 / 8.7) = 115
  p.setAttribute("dur", "8.7");
  p.attributeChangedCallback("dur");
  assert.equal(p._in.step, "115");

  // 60s clip -> step = 50 (5% = 3s)
  p.setAttribute("dur", "60");
  p.attributeChangedCallback("dur");
  assert.equal(p._in.step, "50");
}

// 3. Studio #playerScrub and workspace.css contracts
assert.match(INDEX_HTML, /id="playerScrub"[^>]*step="50"[^>]*aria-valuetext="0:00 of 0:00"/);
assert.match(STUDIO_JS, /computeScrubStep/);
assert.match(STUDIO_JS, /scrub\.setAttribute\('aria-valuetext'/);
assert.match(WORKSPACE_CSS, /\.track:focus-visible\s*\{[^}]*outline:/);
assert.match(WORKSPACE_CSS, /@media \(pointer:coarse\)\s*\{\s*\.track,\.track\.waveform\s*\{\s*min-height:44px;\s*height:44px;\s*\}/);

console.log("PASS: audio seek ARIA, keyboard scrubbing, blind anonymity, and touch-target regression tests succeeded.");
