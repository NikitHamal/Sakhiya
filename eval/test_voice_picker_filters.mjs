#!/usr/bin/env node
// Regression tests for voice picker language filters, search, language badges, and saved favorites:
// - Static HTML/CSS contract for #voicePop, #voiceControls, #voiceSearch, #modelControls, #modelSearch, and SVG icons.
// - Language filtering (all, ne, en, ne-en) and language badges (NE, EN, NE/EN) in both #tiers and #modelList.
// - Case-insensitive search matching label, id, langName(t.lang), and desc.
// - Favorite toggling, top pinning (preserving TIERS order within groups), cross-surface sync, and localStorage persistence.
// - Resilience to missing/throwing localStorage, corrupt JSON, non-array JSON, and stale/unknown tier IDs.
// - Empty-state rendering and one-click reset button.
// - Keeping #voiceMenu open, st.tier unchanged, getVoice uncalled, and background synthesis active when starring or resetting.
// - Preserving st.tier and summary when the selected voice is filtered out.
// - Preserving native Home/End cursor movement in inputs inside .pop in docs/m3e.js.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DOCS = path.resolve(__dirname, "..", "docs");
const INDEX_HTML = fs.readFileSync(path.join(DOCS, "index.html"), "utf-8");
const M3E_CSS = fs.readFileSync(path.join(DOCS, "m3e.css"), "utf-8");
const M3E_JS = fs.readFileSync(path.join(DOCS, "m3e.js"), "utf-8");
const APP_JS = fs.readFileSync(path.join(DOCS, "app.js"), "utf-8");
const STUDIO_JS = fs.readFileSync(path.join(DOCS, "studio.js"), "utf-8");
const TIERS_JSON = JSON.parse(fs.readFileSync(path.join(DOCS, "tiers.json"), "utf-8"));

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
    this.focused = false;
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
    const badgeMatch = this._innerHTML.match(/class="voice-lang-badge"[^>]*data-lang="([^"]+)"[^>]*>([^<]+)</);
    if (badgeMatch) {
      const b = new MockElement("span");
      b.className = "voice-lang-badge";
      b.dataset.lang = badgeMatch[1];
      b.setAttribute("data-lang", badgeMatch[1]);
      b.textContent = badgeMatch[2];
      this.appendChild(b);
    }
    const favMatch = this._innerHTML.match(/<button[^>]*data-fav="([^"]+)"[^>]*aria-pressed="([^"]+)"[^>]*>.*?class="ms (i-star(?:_f)?)"/);
    if (favMatch) {
      const btn = new MockElement("button");
      btn.className = "icon-btn xs voice-fav-btn" + (favMatch[2] === "true" ? " on" : "");
      btn.dataset.fav = favMatch[1];
      btn.setAttribute("data-fav", favMatch[1]);
      btn.setAttribute("aria-pressed", favMatch[2]);
      const icon = new MockElement("span");
      icon.className = "ms " + favMatch[3];
      btn.appendChild(icon);
      this.appendChild(btn);
    }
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
    } else if (this.tagName === "BUTTON") {
      const iconMatch = this._innerHTML.match(/class="ms (i-[a-z0-9_]+)"/);
      if (iconMatch) {
        const icon = new MockElement("span");
        icon.className = "ms " + iconMatch[1];
        this.appendChild(icon);
      }
    }
  }
  get lastElementChild() { return this.children[this.children.length - 1] || null; }
  get lastChild() { return this.children[this.children.length - 1] || this; }
  setAttribute(k, v) { this.attributes[k] = String(v); }
  getAttribute(k) { return this.attributes[k] ?? null; }
  removeAttribute(k) { delete this.attributes[k]; }
  focus() { this.focused = true; }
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
    const event = { target: this, preventDefault() {}, ...ev };
    let cur = this;
    while (cur) {
      if (event.type === "input" && cur === this && typeof cur.oninput === "function") cur.oninput(event);
      for (const fn of (cur._listeners.get(event.type) || [])) fn(event);
      cur = cur.parentElement;
    }
  }
  matches(sel) {
    if (sel.includes(",")) return sel.split(",").some(s => this.matches(s.trim()));
    if (sel === "[data-preview]") return Boolean(this.dataset.preview || this.attributes["data-preview"]);
    if (sel === "[data-fav]") return Boolean(this.dataset.fav || this.attributes["data-fav"]);
    const favEq = sel.match(/^\[data-fav="([^"]+)"\]$/);
    if (favEq) return (this.dataset.fav || this.attributes["data-fav"]) === favEq[1];
    if (sel === "[data-reset-voice-filters]") return Boolean(this.dataset.resetVoiceFilters || this.attributes["data-reset-voice-filters"]);
    if (sel === "[data-reset-model-filters]") return Boolean(this.dataset.resetModelFilters || this.attributes["data-reset-model-filters"]);
    if (sel === "[data-voice-filter]") return Boolean(this.attributes["data-voice-filter"]);
    if (sel === "[data-model-filter]") return Boolean(this.attributes["data-model-filter"]);
    if (sel === "[data-try]") return Boolean(this.dataset.try || this.attributes["data-try"]);
    if (sel === '.opt[role="radio"]') return this.classList.contains("opt") && this.attributes.role === "radio";
    if (sel === ".opt") return this.classList.contains("opt");
    if (sel === ".tier-row") return this.classList.contains("tier-row");
    if (sel === ".voice-lang-badge") return this.classList.contains("voice-lang-badge");
    if (sel === ".voice-empty") return this.classList.contains("voice-empty");
    if (sel === ".model") return this.classList.contains("model");
    if (sel === ".ms") return this.classList.contains("ms");
    if (sel === ".preview-lbl") return this.classList.contains("preview-lbl");
    if (sel === "details.menu[open] > .pop") {
      return this.classList.contains("pop") && this.parentElement && this.parentElement.tagName === "DETAILS" && this.parentElement.classList.contains("menu") && this.parentElement.open;
    }
    if (sel === ":scope > .pop") return this.classList.contains("pop");
    if (sel === "details.menu") return this.tagName === "DETAILS" && this.classList.contains("menu");
    if (sel === "input") return this.tagName === "INPUT";
    if (sel === "button") return this.tagName === "BUTTON";
    return false;
  }
  querySelectorAll(sel) {
    const out = [];
    if (sel === ":scope > .pop") {
      return this.children.filter(ch => ch.classList.contains("pop"));
    }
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
    this.dispatchEvent({ type: "click", target: this });
  }
}

function makeChips(attr) {
  const wrap = new MockElement("div");
  wrap.className = "voice-chips";
  for (const val of ["all", "favorites", "ne", "en", "ne-en"]) {
    const btn = new MockElement("button");
    btn.className = "chip";
    btn.setAttribute(attr, val);
    btn.setAttribute("aria-pressed", val === "all" ? "true" : "false");
    wrap.appendChild(btn);
  }
  return wrap;
}

function createStudioEnv({ storage = undefined } = {}) {
  const byId = new Map();
  const ids = [
    "text", "count", "presets", "clearText", "langNotice", "langNoticeText",
    "switchNeVoice", "tryEnExample", "msg", "go", "golbl", "mdl", "rtf",
    "loadWave", "player", "playerToggle", "playerReplay", "playerWave",
    "playerScrub", "playerTime", "playerMeta", "exportSplit", "dl", "dlLbl",
    "exportFmt", "devaPreview", "devaPreviewLabel", "devaPreviewText",
    "tabSettings", "tabHistory", "settingsPanel", "historyPanel", "historyCount",
    "historyNotice", "historyList", "historyUsage", "clearHistory", "voiceMenu",
    "voicePop", "voiceControls", "voiceSearch", "voiceShape", "voiceName",
    "voiceMeta", "tiers", "primarySliders", "controlHint", "reset",
    "modelControls", "modelSearch", "modelList", "storage", "storageTotal",
    "clearModels", "studio",
  ];
  for (const id of ids) {
    const tag = id === "text" ? "textarea"
      : id === "exportFmt" ? "select"
      : id === "voiceMenu" ? "details"
      : (id === "voiceSearch" || id === "modelSearch") ? "input"
      : "div";
    const el = new MockElement(tag);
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
  const voiceMenu = byId.get("#voiceMenu");
  voiceMenu.className = "menu voice-menu";
  const voicePop = byId.get("#voicePop");
  voicePop.className = "pop voice-pop";
  const voiceControls = byId.get("#voiceControls");
  voiceControls.className = "voice-controls";
  voiceControls.appendChild(byId.get("#voiceSearch"));
  voiceControls.appendChild(makeChips("data-voice-filter"));
  voicePop.appendChild(voiceControls);
  voicePop.appendChild(byId.get("#tiers"));
  voiceMenu.appendChild(voicePop);

  const modelControls = byId.get("#modelControls");
  modelControls.className = "model-controls";
  modelControls.appendChild(byId.get("#modelSearch"));
  modelControls.appendChild(makeChips("data-model-filter"));

  const examplesMenu = new MockElement("details");
  examplesMenu.className = "examples";
  byId.set(".examples", examplesMenu);

  const docListeners = new Map();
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
      for (const root of [byId.get("#tiers"), byId.get("#modelList"), byId.get("#voiceControls"), byId.get("#modelControls")]) {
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

  let loadCalls = 0;
  let activeStudioPb = null;
  const mockVoice = {
    _disposed: false,
    info: { loadMs: 10 },
    async switchModel() { loadCalls++; return mockVoice; },
    play() {
      const handlers = new Map();
      const pb = {
        playing: true,
        paused: false,
        synthesizing: true,
        bufferingComplete: false,
        totalChunks: 2,
        bufferedChunks: 1,
        currentChunkIndex: 0,
        bufferedDuration: 1,
        estimatedDuration: 2,
        duration: 2,
        currentTime: 0,
        cancelCalls: 0,
        stopCalls: 0,
        on(ev, fn) { handlers.set(ev, fn); },
        stop() { this.playing = false; this.stopCalls++; },
        cancel() { this.playing = false; this.synthesizing = false; this.cancelCalls++; },
        pause() { this.playing = false; this.paused = true; },
        resume() { this.playing = true; this.paused = false; },
        replay() { this.playing = true; this.paused = false; },
      };
      activeStudioPb = pb;
      return pb;
    },
  };

  const Sakhiya = {
    base: "https://example.test/",
    models: Object.fromEntries(TIERS_JSON.tiers.map(t => [t.id, { bytes: t.gguf_bytes ?? t.int8_bytes, label: t.label }])),
    warm() {},
    resolveModelUrls: () => [],
    async load() { loadCalls++; return mockVoice; },
  };

  const defaultStore = new Map();
  const localStorageObj = storage !== undefined ? storage : {
    getItem: k => defaultStore.has(k) ? defaultStore.get(k) : null,
    setItem: (k, v) => { defaultStore.set(k, String(v)); },
    removeItem: k => { defaultStore.delete(k); },
  };

  const ctx = {
    console,
    document,
    Sakhiya,
    localStorage: localStorageObj,
    URL,
    Blob,
    Event: class Event { constructor(type) { this.type = type; } },
    CustomEvent: class CustomEvent { constructor(type, init) { this.type = type; this.detail = init?.detail; } },
    location: { href: "https://example.test/index.html", hash: "#studio" },
    performance: { now: () => 0 },
    setTimeout,
    clearTimeout,
    requestAnimationFrame: () => 1,
    cancelAnimationFrame: () => {},
    addEventListener() {},
    fetch: async url => {
      if (String(url).includes("tiers.json")) {
        return { ok: true, json: async () => structuredClone(TIERS_JSON) };
      }
      return { ok: false, status: 404, json: async () => ({}) };
    },
  };
  ctx.window = ctx;
  vm.createContext(ctx);
  vm.runInContext(APP_JS, ctx, { filename: "docs/app.js" });
  vm.runInContext(STUDIO_JS, ctx, { filename: "docs/studio.js" });

  return {
    ctx,
    byId,
    document,
    defaultStore,
    getTier: () => vm.runInContext("st.tier", ctx),
    getLoadCalls: () => loadCalls,
    getActiveStudioPb: () => activeStudioPb,
  };
}

// ---- Test 1: Static HTML and CSS contracts ----
{
  assert.match(INDEX_HTML, /id="voicePop"[^>]*>/, "docs/index.html must wrap #tiers in #voicePop");
  assert.match(INDEX_HTML, /id="voiceControls"/, "docs/index.html must include #voiceControls");
  assert.match(INDEX_HTML, /id="voiceSearch"/, "docs/index.html must include #voiceSearch");
  assert.match(INDEX_HTML, /id="modelControls"/, "docs/index.html must include #modelControls");
  assert.match(INDEX_HTML, /id="modelSearch"/, "docs/index.html must include #modelSearch");
  for (const f of ["all", "favorites", "ne", "en", "ne-en"]) {
    assert.ok(INDEX_HTML.includes(`data-voice-filter="${f}"`), `Missing voice filter chip ${f}`);
    assert.ok(INDEX_HTML.includes(`data-model-filter="${f}"`), `Missing model filter chip ${f}`);
  }
  assert.match(M3E_CSS, /\.i-star\s*\{/, "docs/m3e.css must define .i-star");
  assert.match(M3E_CSS, /\.i-star_f\s*\{/, "docs/m3e.css must define .i-star_f");
  assert.match(M3E_CSS, /\.i-search\s*\{/, "docs/m3e.css must define .i-search");
}

// ---- Test 2: Default render, language badges, and language filtering ----
{
  const env = createStudioEnv();
  await flush();

  const tiersBox = env.byId.get("#tiers");
  const modelList = env.byId.get("#modelList");
  assert.equal(tiersBox.children.length, 9, "Expected 9 default rows in #tiers");
  assert.equal(modelList.children.length, 9, "Expected 9 default cards in #modelList");

  // Verify language badges on rows and cards
  const tierBadges = new Map(tiersBox.children.map(r => [r.dataset.id, r.querySelector(".voice-lang-badge")?.textContent]));
  assert.equal(tierBadges.get("sakhiya-laya"), "NE");
  assert.equal(tierBadges.get("sakhiya-laya-en"), "EN");
  assert.equal(tierBadges.get("sakhiya-laya-bi"), "NE/EN");
  assert.equal(tierBadges.get("sakhiya-2-lite-bi"), "NE/EN");

  const cardBadges = new Map(modelList.children.map(c => [c.dataset.id, c.querySelector(".voice-lang-badge")?.textContent]));
  assert.equal(cardBadges.get("sakhiya-laya"), "NE");
  assert.equal(cardBadges.get("sakhiya-laya-en"), "EN");
  assert.equal(cardBadges.get("sakhiya-laya-bi"), "NE/EN");

  // Filter #voiceControls by ne, en, ne-en
  const clickVoiceChip = val => {
    const chip = env.byId.get("#voiceControls").querySelectorAll("[data-voice-filter]").find(b => b.getAttribute("data-voice-filter") === val);
    chip.click();
  };
  clickVoiceChip("ne");
  assert.equal(tiersBox.children.length, 6, "Nepali filter should match 6 models");
  assert.equal(modelList.children.length, 9, "Studio voice filter must not filter #modelList");

  clickVoiceChip("en");
  assert.deepEqual(tiersBox.children.map(r => r.dataset.id), ["sakhiya-laya-en"]);
  // Filtering out the currently selected voice must preserve st.tier and summary
  assert.equal(env.getTier(), "sakhiya-laya", "Filtering out active voice must keep st.tier unchanged");
  assert.equal(env.byId.get("#voiceName").textContent, "Sakhiya Laya", "Summary voiceName must stay unchanged");

  clickVoiceChip("ne-en");
  assert.deepEqual(tiersBox.children.map(r => r.dataset.id), ["sakhiya-laya-bi", "sakhiya-2-lite-bi"]);

  // Filter #modelControls independently
  const clickModelChip = val => {
    const chip = env.byId.get("#modelControls").querySelectorAll("[data-model-filter]").find(b => b.getAttribute("data-model-filter") === val);
    chip.click();
  };
  clickModelChip("en");
  assert.deepEqual(modelList.children.map(c => c.dataset.id), ["sakhiya-laya-en"]);
}

// ---- Test 3: Instant search matching label, id, langName, and desc ----
{
  const env = createStudioEnv();
  await flush();

  const voiceSearch = env.byId.get("#voiceSearch");
  const tiersBox = env.byId.get("#tiers");

  // Search by label/id
  voiceSearch.value = "femto";
  voiceSearch.dispatchEvent({ type: "input" });
  assert.deepEqual(tiersBox.children.map(r => r.dataset.id), ["sakhiya-2-femto"]);

  // Search by description keyword ("code switching")
  voiceSearch.value = "CODE SWITCHING";
  voiceSearch.dispatchEvent({ type: "input" });
  assert.deepEqual(tiersBox.children.map(r => r.dataset.id), ["sakhiya-laya-bi", "sakhiya-2-lite-bi"]);

  // Search by langName ("English")
  voiceSearch.value = "english";
  voiceSearch.dispatchEvent({ type: "input" });
  assert.deepEqual(tiersBox.children.map(r => r.dataset.id), ["sakhiya-laya-en", "sakhiya-laya-bi", "sakhiya-2-lite-bi"]);

  // Empty state + one-click reset
  voiceSearch.value = "no-such-voice-xyz";
  voiceSearch.dispatchEvent({ type: "input" });
  assert.equal(tiersBox.querySelectorAll(".tier-row").length, 0);
  const resetBtn = tiersBox.querySelector("[data-reset-voice-filters]");
  assert.ok(resetBtn, "Empty state must render reset button");
  resetBtn.click();
  assert.equal(voiceSearch.value, "", "Reset must clear search input");
  assert.equal(tiersBox.children.length, 9, "Reset must restore all 9 voices");
}

// ---- Test 4: Favorite toggling, top pinning, persistence, menu open, and synthesis guard ----
{
  const env = createStudioEnv();
  await flush();

  const voiceMenu = env.byId.get("#voiceMenu");
  voiceMenu.open = true;

  // Start background synthesis in studio.js
  await env.byId.get("#go").click();
  await flush();
  const pb = env.getActiveStudioPb();
  assert.ok(pb && pb.synthesizing, "Background synthesis should be active");

  // Star sakhiya-2-femto (originally last) and sakhiya-laya-en (originally 3rd)
  const tiersBox = env.byId.get("#tiers");
  const modelList = env.byId.get("#modelList");

  const favFemto = tiersBox.querySelector('[data-fav="sakhiya-2-femto"]');
  assert.equal(favFemto.closest(".opt"), null, "Favorite button must sit outside .opt[role=radio]");
  favFemto.click();

  assert.equal(voiceMenu.open, true, "Toggling favorite must keep #voiceMenu open");
  assert.equal(env.getTier(), "sakhiya-laya", "Toggling favorite must not change st.tier");
  assert.equal(env.getLoadCalls(), 1, "Toggling favorite must not trigger another model load");
  assert.equal(pb.cancelCalls, 0, "Toggling favorite must not cancel active background synthesis");

  const favEn = tiersBox.querySelector('[data-fav="sakhiya-laya-en"]');
  favEn.click();

  // Favorites pinned to top, preserving original TIERS order (sakhiya-laya-en before sakhiya-2-femto)
  const tierOrder = tiersBox.children.map(r => r.dataset.id);
  const cardOrder = modelList.children.map(c => c.dataset.id);
  assert.deepEqual(tierOrder.slice(0, 3), ["sakhiya-laya-en", "sakhiya-2-femto", "sakhiya-laya"]);
  assert.deepEqual(cardOrder.slice(0, 3), ["sakhiya-laya-en", "sakhiya-2-femto", "sakhiya-laya"]);

  // Verify aria-pressed and filled star icon on both surfaces
  assert.equal(tiersBox.querySelector('[data-fav="sakhiya-laya-en"]').getAttribute("aria-pressed"), "true");
  assert.equal(modelList.querySelector('[data-fav="sakhiya-laya-en"]').getAttribute("aria-pressed"), "true");
  assert.ok(tiersBox.querySelector('[data-fav="sakhiya-laya-en"]').querySelector(".ms").classList.contains("i-star_f"));
  assert.ok(modelList.querySelector('[data-fav="sakhiya-laya-en"]').querySelector(".ms").classList.contains("i-star_f"));

  // Verify localStorage persistence
  const saved = JSON.parse(env.defaultStore.get("sakhiya-voice-favorites-v1"));
  assert.deepEqual(new Set(saved), new Set(["sakhiya-2-femto", "sakhiya-laya-en"]));

  // Favorites filter chip shows only starred voices
  const favChip = env.byId.get("#voiceControls").querySelectorAll("[data-voice-filter]").find(b => b.getAttribute("data-voice-filter") === "favorites");
  favChip.click();
  assert.deepEqual(tiersBox.children.map(r => r.dataset.id), ["sakhiya-laya-en", "sakhiya-2-femto"]);

  // Unstarring both shows empty state; reset does not cancel background synthesis
  tiersBox.querySelector('[data-fav="sakhiya-laya-en"]').click();
  tiersBox.querySelector('[data-fav="sakhiya-2-femto"]').click();
  assert.equal(tiersBox.querySelectorAll(".tier-row").length, 0);
  const resetBtn = tiersBox.querySelector("[data-reset-voice-filters]");
  resetBtn.click();
  assert.equal(pb.cancelCalls, 0, "Clicking reset filters inside #tiers must not cancel background synthesis");
  assert.equal(tiersBox.children.length, 9);
}

// ---- Test 5: localStorage reload, stale IDs, corrupt JSON, and throwing/missing storage ----
{
  // Reload with valid + stale IDs
  const store = new Map([["sakhiya-voice-favorites-v1", JSON.stringify(["removed-old-voice", "sakhiya-2-nano", 42, ""])]]);
  const env = createStudioEnv({
    storage: {
      getItem: k => store.has(k) ? store.get(k) : null,
      setItem: (k, v) => store.set(k, String(v)),
    },
  });
  await flush();
  assert.equal(env.byId.get("#tiers").children[0].dataset.id, "sakhiya-2-nano", "Persisted favorite should pin to top on reload");
  assert.deepEqual(Array.from(env.ctx.SakhiyaVoicePicker.getFavorites()), ["sakhiya-2-nano"], "Stale/invalid IDs must be pruned silently");

  // Corrupt JSON
  const corruptEnv = createStudioEnv({
    storage: {
      getItem: () => "{not valid json",
      setItem: () => {},
    },
  });
  await flush();
  assert.equal(corruptEnv.byId.get("#tiers").children.length, 9);
  assert.deepEqual(Array.from(corruptEnv.ctx.SakhiyaVoicePicker.getFavorites()), []);

  // Throwing localStorage
  const throwingEnv = createStudioEnv({
    storage: {
      getItem: () => { throw new Error("SecurityError"); },
      setItem: () => { throw new Error("QuotaExceededError"); },
    },
  });
  await flush();
  assert.equal(throwingEnv.byId.get("#tiers").children.length, 9);
  throwingEnv.byId.get("#tiers").querySelector('[data-fav="sakhiya-2-nano"]').click();
  assert.equal(throwingEnv.byId.get("#tiers").children[0].dataset.id, "sakhiya-2-nano", "In-memory favorite toggle still works if localStorage throws");

  // Unavailable localStorage (null)
  const nullStorageEnv = createStudioEnv({ storage: null });
  await flush();
  assert.equal(nullStorageEnv.byId.get("#tiers").children.length, 9);
}

// ---- Test 6: docs/m3e.js preserves Home/End inside input/textarea inside .pop ----
{
  const docListeners = new Map();
  const menu = new MockElement("details");
  menu.className = "menu voice-menu";
  menu.open = true;
  const pop = new MockElement("div");
  pop.className = "pop voice-pop";
  const searchInput = new MockElement("input");
  searchInput.type = "search";
  const opt1 = new MockElement("button");
  opt1.className = "opt";
  const opt2 = new MockElement("button");
  opt2.className = "opt";
  pop.appendChild(searchInput);
  pop.appendChild(opt1);
  pop.appendChild(opt2);
  menu.appendChild(pop);

  const ctx = {
    document: {
      documentElement: { dataset: {} },
      activeElement: searchInput,
      querySelectorAll: sel => sel === "details.menu[open]" ? [menu] : [],
      addEventListener(type, fn) {
        if (!docListeners.has(type)) docListeners.set(type, []);
        docListeners.get(type).push(fn);
      },
    },
    customElements: { define() {} },
    HTMLElement: class HTMLElement {},
    HTMLInputElement: class HTMLInputElement { get value() { return ""; } set value(_) {} },
    MutationObserver: class MutationObserver { observe() {} disconnect() {} },
    matchMedia: () => ({ matches: false, addEventListener() {} }),
    addEventListener() {},
    removeEventListener() {},
    requestAnimationFrame: () => 1,
    cancelAnimationFrame() {},
    localStorage: { getItem: () => null, setItem() {} },
  };
  ctx.window = ctx;
  vm.createContext(ctx);
  vm.runInContext(M3E_JS, ctx, { filename: "docs/m3e.js" });

  const fireKey = (target, key) => {
    let prevented = false;
    const ev = { target, key, preventDefault() { prevented = true; } };
    for (const fn of (docListeners.get("keydown") || [])) fn(ev);
    return prevented;
  };

  assert.equal(fireKey(searchInput, "Home"), false, "Home inside search input must not call preventDefault()");
  assert.equal(fireKey(searchInput, "End"), false, "End inside search input must not call preventDefault()");
  assert.equal(fireKey(searchInput, "ArrowDown"), true, "ArrowDown from search input should move focus to first option");
  assert.equal(opt1.focused, true, "ArrowDown from search input should focus first .opt");

  opt2.focused = false;
  assert.equal(fireKey(opt1, "End"), true, "End on .opt should move focus to last .opt");
  assert.equal(opt2.focused, true, "End on .opt should focus last .opt");
}

console.log("PASS: voice picker language filters, search, favorites persistence, empty-state reset, and popover keyboard tests succeeded.");
