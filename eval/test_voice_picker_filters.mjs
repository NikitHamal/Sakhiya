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
import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DOCS = path.resolve(__dirname, "..", "docs");
const INDEX_HTML = fs.readFileSync(path.join(DOCS, "index.html"), "utf-8");
const M3E_CSS = fs.readFileSync(path.join(DOCS, "m3e.css"), "utf-8");
const WORKSPACE_CSS = fs.readFileSync(path.join(DOCS, "styles", "workspace.css"), "utf-8");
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
  constructor(tag = "div", doc = null) {
    this.tagName = tag.toUpperCase();
    this._doc = doc;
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
    if (this._doc && this._doc.activeElement && this._doc.activeElement !== this && this.contains(this._doc.activeElement)) {
      this._doc.activeElement = this._doc.body;
    }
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
  focus() {
    this.focused = true;
    if (this._doc) this._doc.activeElement = this;
  }
  remove() {}
  contains(node) { return node === this || this.children.some(c => c.contains(node)); }
  _setDoc(doc) {
    this._doc = doc;
    for (const c of this.children) c._setDoc(doc);
  }
  appendChild(child) {
    child.parentElement = this;
    if (this._doc && !child._doc) child._setDoc(this._doc);
    this.children.push(child);
    return child;
  }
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
    if (sel === '.opt[aria-current="true"]') return this.classList.contains("opt") && this.attributes["aria-current"] === "true";
    if (sel === '.opt[aria-checked="true"]') return this.classList.contains("opt") && this.attributes["aria-checked"] === "true";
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
    if (sel === "button:not([disabled])") return this.tagName === "BUTTON" && !this.disabled;
    if (sel === "a[href]") return this.tagName === "A" && "href" in this.attributes;
    if (sel === "input:not([disabled])") return this.tagName === "INPUT" && !this.disabled;
    if (sel === "select:not([disabled])") return this.tagName === "SELECT" && !this.disabled;
    if (sel === "textarea:not([disabled])") return this.tagName === "TEXTAREA" && !this.disabled;
    if (sel === '[tabindex]:not([tabindex="-1"])') return "tabindex" in this.attributes && this.attributes.tabindex !== "-1";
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
  const body = new MockElement("body");
  const document = {
    body,
    activeElement: body,
    createElement: tag => new MockElement(tag, document),
    querySelector(sel) {
      if (byId.has(sel)) return byId.get(sel);
      if (sel.startsWith("#r_") || sel.startsWith("#v_")) {
        if (!byId.has(sel)) {
          const e = new MockElement(sel.startsWith("#r_") ? "input" : "b", document);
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
  };
  body._setDoc(document);
  for (const el of byId.values()) el._setDoc(document);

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
  assert.match(
    WORKSPACE_CSS,
    /#tiers\s+\.tier-cell-voice\s*\{[^}]*flex:\s*1\s+1\s+0[^}]*min-width:\s*0[^}]*display:\s*flex/,
    "docs/styles/workspace.css must apply flex:1 1 0; min-width:0; display:flex to #tiers .tier-cell-voice"
  );
  assert.match(
    WORKSPACE_CSS,
    /#tiers\s+\.tier-cell-fav\s*,\s*#tiers\s+\.tier-cell-preview\s*\{[^}]*flex:\s*none[^}]*display:\s*flex/,
    "docs/styles/workspace.css must apply flex:none; display:flex to #tiers .tier-cell-fav and .tier-cell-preview"
  );
  const mobileVoiceMedia = WORKSPACE_CSS.match(/@media\s*\(max-width:839px\)\s*,\s*\(pointer:coarse\)\s*\{[^}]*\.voice-search[\s\S]*?\n\}/);
  assert.ok(mobileVoiceMedia, "docs/styles/workspace.css must define mobile touch-target rules for voice controls");
  assert.match(
    mobileVoiceMedia[0],
    /\.voice-fav-btn\s*,\s*#tiers\s+\.voice-preview-btn\s*\{[^}]*min-width:\s*44px[^}]*min-height:\s*44px/,
    "docs/styles/workspace.css must preserve 44px minimum touch targets for .voice-fav-btn and #tiers .voice-preview-btn on mobile/coarse pointers"
  );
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

// ---- Test 7: Focus-eviction recovery on filter reset and favorite removal ----
{
  const env = createStudioEnv();
  await flush();

  const voiceMenu = env.byId.get("#voiceMenu");
  const voiceSearch = env.byId.get("#voiceSearch");
  const tiersBox = env.byId.get("#tiers");
  const modelSearch = env.byId.get("#modelSearch");
  const modelList = env.byId.get("#modelList");
  voiceMenu.open = true;

  // 7a. Resetting empty Studio voice filter restores focus to active .opt (never document.body)
  voiceSearch.value = "no-such-voice-xyz";
  voiceSearch.dispatchEvent({ type: "input" });
  const resetVoiceBtn = tiersBox.querySelector("[data-reset-voice-filters]");
  assert.ok(resetVoiceBtn, "Empty voice filter state must render Reset filters button");
  resetVoiceBtn.focus();
  assert.equal(env.document.activeElement, resetVoiceBtn);
  resetVoiceBtn.click();
  assert.equal(voiceMenu.open, true, "Resetting voice filters must keep #voiceMenu open");
  assert.notEqual(env.document.activeElement, env.document.body, "resetVoiceFilters must not drop focus to document.body");
  assert.equal(env.document.activeElement.dataset.id, "sakhiya-laya", "resetVoiceFilters must focus the active .opt");
  assert.equal(env.document.activeElement.getAttribute("aria-current"), "true");

  // 7b. Resetting empty Models filter restores focus to #modelSearch (never document.body)
  modelSearch.value = "no-such-model-xyz";
  modelSearch.dispatchEvent({ type: "input" });
  const resetModelBtn = modelList.querySelector("[data-reset-model-filters]");
  assert.ok(resetModelBtn, "Empty model filter state must render Reset filters button");
  resetModelBtn.focus();
  resetModelBtn.click();
  assert.notEqual(env.document.activeElement, env.document.body, "resetModelFilters must not drop focus to document.body");
  assert.equal(env.document.activeElement, modelSearch, "resetModelFilters must focus #modelSearch");

  // 7c. Un-starring favorites inside Studio Favorites filter moves focus to adjacent [data-fav], then Reset filters
  tiersBox.querySelector('[data-fav="sakhiya-laya"]').click();
  tiersBox.querySelector('[data-fav="sakhiya-laya-en"]').click();
  tiersBox.querySelector('[data-fav="sakhiya-2-femto"]').click();
  const studioFavChip = env.byId.get("#voiceControls").querySelectorAll("[data-voice-filter]").find(b => b.getAttribute("data-voice-filter") === "favorites");
  studioFavChip.click();
  assert.deepEqual(tiersBox.children.map(r => r.dataset.id), ["sakhiya-laya", "sakhiya-laya-en", "sakhiya-2-femto"]);

  // Remove first favorite -> focus moves to new row 0 (sakhiya-laya-en)
  const firstFav = tiersBox.querySelector('[data-fav="sakhiya-laya"]');
  firstFav.focus();
  firstFav.click();
  assert.equal(voiceMenu.open, true, "Un-starring inside #tiers must keep #voiceMenu open");
  assert.notEqual(env.document.activeElement, env.document.body, "Un-starring first favorite must not drop focus to document.body");
  assert.equal(env.document.activeElement.dataset.fav, "sakhiya-laya-en", "Focus must move to next remaining favorite button");

  // Remove last favorite in 2-item list -> focus moves to previous row (sakhiya-laya-en)
  const lastFav = tiersBox.querySelector('[data-fav="sakhiya-2-femto"]');
  lastFav.focus();
  lastFav.click();
  assert.notEqual(env.document.activeElement, env.document.body, "Un-starring trailing favorite must not drop focus to document.body");
  assert.equal(env.document.activeElement.dataset.fav, "sakhiya-laya-en", "Focus must fall back to previous row favorite button");

  // Remove final remaining favorite -> focus moves to empty-state Reset filters button
  const finalFav = tiersBox.querySelector('[data-fav="sakhiya-laya-en"]');
  finalFav.focus();
  finalFav.click();
  assert.notEqual(env.document.activeElement, env.document.body, "Un-starring last favorite must not drop focus to document.body");
  assert.equal(env.document.activeElement, tiersBox.querySelector("[data-reset-voice-filters]"), "Focus must move to Reset filters when Favorites becomes empty");

  // 7d. Same un-starring fallback inside Models Favorites filter
  modelList.querySelector('[data-fav="sakhiya-laya-en"]').click();
  modelList.querySelector('[data-fav="sakhiya-2-femto"]').click();
  const modelFavChip = env.byId.get("#modelControls").querySelectorAll("[data-model-filter]").find(b => b.getAttribute("data-model-filter") === "favorites");
  modelFavChip.click();
  assert.deepEqual(modelList.children.map(c => c.dataset.id), ["sakhiya-laya-en", "sakhiya-2-femto"]);

  const modelFirstFav = modelList.querySelector('[data-fav="sakhiya-laya-en"]');
  modelFirstFav.focus();
  modelFirstFav.click();
  assert.notEqual(env.document.activeElement, env.document.body, "Un-starring model favorite must not drop focus to document.body");
  assert.equal(env.document.activeElement.dataset.fav, "sakhiya-2-femto", "Model favorite focus must move to remaining favorite button");

  const modelFinalFav = modelList.querySelector('[data-fav="sakhiya-2-femto"]');
  modelFinalFav.focus();
  modelFinalFav.click();
  assert.notEqual(env.document.activeElement, env.document.body, "Un-starring last model favorite must not drop focus to document.body");
  assert.equal(env.document.activeElement, modelList.querySelector("[data-reset-model-filters]"), "Model focus must move to Reset filters when Favorites becomes empty");
}

// ---- Test 8: Real headless Chromium layout clipping, alignment, touch targets, and focus ----
async function runBrowserLayoutAndFocusChecks() {
  const chromeCandidates = [
    process.env.CHROME_PATH,
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
  ].filter(Boolean);
  const chromeBin = chromeCandidates.find(p => fs.existsSync(p));
  if (!chromeBin) {
    console.log("SKIP: headless Chromium layout check (no Chrome/Chromium binary found)");
    return;
  }

  const mimeTypes = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
  };

  const server = http.createServer((req, res) => {
    const reqPath = (req.url || "/").split("?")[0];
    const rel = reqPath === "/" ? "index.html" : reqPath.replace(/^\/+/, "");
    const full = path.resolve(DOCS, rel);
    if (!full.startsWith(DOCS) || !fs.existsSync(full) || fs.statSync(full).isDirectory()) {
      res.writeHead(404);
      res.end("Not found");
      return;
    }
    const ext = path.extname(full);
    res.writeHead(200, { "Content-Type": mimeTypes[ext] || "application/octet-stream" });
    fs.createReadStream(full).pipe(res);
  });

  await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();
  const baseUrl = `http://127.0.0.1:${port}/index.html`;

  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), "sakhiya-voice-picker-"));
  const chrome = spawn(chromeBin, [
    "--headless=new",
    "--no-sandbox",
    "--disable-gpu",
    "--disable-dev-shm-usage",
    "--no-first-run",
    "--no-default-browser-check",
    `--user-data-dir=${userDataDir}`,
    "--remote-debugging-port=0",
    baseUrl,
  ], { stdio: ["ignore", "pipe", "pipe"] });

  let ws;
  try {
    const wsUrl = await new Promise((resolve, reject) => {
      let stderr = "";
      const timer = setTimeout(() => reject(new Error("Timed out waiting for Chrome DevTools URL: " + stderr)), 15000);
      chrome.stderr.on("data", chunk => {
        stderr += chunk.toString();
        const m = stderr.match(/DevTools listening on (ws:\/\/[^\s]+)/);
        if (m) {
          clearTimeout(timer);
          resolve(m[1]);
        }
      });
      chrome.once("exit", code => {
        clearTimeout(timer);
        reject(new Error(`Chrome exited early (${code}): ${stderr}`));
      });
    });

    const debugOrigin = wsUrl.replace(/^ws:\/\//, "http://").replace(/\/devtools\/.*$/, "");
    let pageTarget = null;
    for (let attempt = 0; attempt < 80; attempt++) {
      const targets = await fetch(`${debugOrigin}/json/list`).then(r => r.json());
      pageTarget = targets.find(t => t.type === "page" && t.webSocketDebuggerUrl && String(t.url || "").startsWith(baseUrl));
      if (pageTarget) break;
      await new Promise(r => setTimeout(r, 50));
    }
    assert.ok(pageTarget && pageTarget.webSocketDebuggerUrl, "Expected a Chromium page target for " + baseUrl);

    ws = new WebSocket(pageTarget.webSocketDebuggerUrl);
    await new Promise((resolve, reject) => {
      ws.addEventListener("open", resolve, { once: true });
      ws.addEventListener("error", reject, { once: true });
    });

    let msgId = 0;
    const pending = new Map();
    ws.addEventListener("message", ev => {
      const msg = JSON.parse(String(ev.data));
      if (msg.id && pending.has(msg.id)) {
        const { resolve, reject } = pending.get(msg.id);
        pending.delete(msg.id);
        if (msg.error) reject(new Error(msg.error.message));
        else resolve(msg.result);
      }
    });
    const send = (method, params = {}) => new Promise((resolve, reject) => {
      const id = ++msgId;
      pending.set(id, { resolve, reject });
      ws.send(JSON.stringify({ id, method, params }));
    });
    const evaluate = async expression => {
      const res = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
      if (res.exceptionDetails) {
        throw new Error(res.exceptionDetails.exception?.description || res.exceptionDetails.text || "Evaluation failed");
      }
      return res.result?.value;
    };

    await send("Page.enable");
    await send("Runtime.enable");

    // Wait for page load and #tiers to populate with all 9 voice rows
    const deadline = Date.now() + 15000;
    let ready = false;
    while (Date.now() < deadline) {
      try {
        ready = await evaluate(`Boolean(document.readyState === 'complete' && document.getElementById('voiceMenu') && document.querySelectorAll('#tiers .tier-row').length >= 9)`);
        if (ready) break;
      } catch {
        // Execution context may still be initializing during initial load
      }
      await new Promise(r => setTimeout(r, 50));
    }
    assert.equal(ready, true, "Timed out waiting for #voiceMenu and #tiers rows in headless Chromium");

    for (const vp of [
      { name: "desktop", width: 1440, height: 900, mobile: false },
      { name: "mobile", width: 390, height: 844, mobile: true },
    ]) {
      await send("Emulation.setDeviceMetricsOverride", {
        width: vp.width,
        height: vp.height,
        deviceScaleFactor: 1,
        mobile: vp.mobile,
      });

      const metrics = await evaluate(`(() => {
        const menu = document.getElementById('voiceMenu');
        menu.open = true;
        const tiers = document.getElementById('tiers');
        const tiersRect = tiers.getBoundingClientRect();
        const rows = Array.from(tiers.querySelectorAll('.tier-row')).map(row => {
          const fav = row.querySelector('.voice-fav-btn');
          const prev = row.querySelector('.voice-preview-btn');
          const favRect = fav.getBoundingClientRect();
          const prevRect = prev.getBoundingClientRect();
          return {
            id: row.dataset.id,
            fav: { left: favRect.left, right: favRect.right, width: favRect.width, height: favRect.height },
            prev: { left: prevRect.left, right: prevRect.right, width: prevRect.width, height: prevRect.height },
          };
        });
        return {
          tiers: { left: tiersRect.left, right: tiersRect.right, width: tiersRect.width },
          rows,
        };
      })()`);

      assert.equal(metrics.rows.length, 9, `${vp.name}: expected 9 voice rows`);
      const favLefts = metrics.rows.map(r => r.fav.left);
      const prevLefts = metrics.rows.map(r => r.prev.left);
      for (const r of metrics.rows) {
        assert.ok(r.fav.width > 0 && r.fav.height > 0, `${vp.name}: ${r.id} fav button must have non-zero size`);
        assert.ok(r.prev.width > 0 && r.prev.height > 0, `${vp.name}: ${r.id} preview button must have non-zero size`);
        assert.ok(
          r.fav.left >= metrics.tiers.left - 0.5 && r.fav.right <= metrics.tiers.right + 0.5,
          `${vp.name}: ${r.id} fav button (${r.fav.left}..${r.fav.right}) clipped outside #tiers (${metrics.tiers.left}..${metrics.tiers.right})`
        );
        assert.ok(
          r.prev.left >= metrics.tiers.left - 0.5 && r.prev.right <= metrics.tiers.right + 0.5,
          `${vp.name}: ${r.id} preview button (${r.prev.left}..${r.prev.right}) clipped outside #tiers (${metrics.tiers.left}..${metrics.tiers.right})`
        );
        assert.ok(
          Math.abs(r.fav.left - favLefts[0]) <= 1,
          `${vp.name}: ${r.id} fav button misaligned (${r.fav.left} vs ${favLefts[0]})`
        );
        assert.ok(
          Math.abs(r.prev.left - prevLefts[0]) <= 1,
          `${vp.name}: ${r.id} preview button misaligned (${r.prev.left} vs ${prevLefts[0]})`
        );
        if (vp.mobile) {
          assert.ok(r.fav.width >= 43.5 && r.fav.height >= 43.5, `${vp.name}: ${r.id} fav button must be >=44x44 (${r.fav.width}x${r.fav.height})`);
          assert.ok(r.prev.width >= 43.5 && r.prev.height >= 43.5, `${vp.name}: ${r.id} preview button must be >=44x44 (${r.prev.width}x${r.prev.height})`);
        }
      }
    }

    // Live browser focus retention tests on desktop viewport
    await send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
    const focusChecks = await evaluate(`(() => {
      const results = {};
      const menu = document.getElementById('voiceMenu');
      const tiers = document.getElementById('tiers');
      const voiceSearch = document.getElementById('voiceSearch');
      menu.open = true;

      // 1. Studio Reset filters focus
      voiceSearch.value = 'no-match-xyz';
      voiceSearch.dispatchEvent(new Event('input', { bubbles: true }));
      const resetVoice = tiers.querySelector('[data-reset-voice-filters]');
      resetVoice.focus();
      resetVoice.click();
      results.voiceResetTag = document.activeElement.tagName;
      results.voiceResetInTiers = tiers.contains(document.activeElement);
      results.voiceResetMenuOpen = menu.open;

      // 2. Studio Favorites un-starring focus chain
      tiers.querySelector('[data-fav="sakhiya-laya-en"]').click();
      tiers.querySelector('[data-fav="sakhiya-2-femto"]').click();
      document.querySelector('#voiceControls [data-voice-filter="favorites"]').click();
      const firstFav = tiers.querySelector('[data-fav="sakhiya-laya-en"]');
      firstFav.focus();
      firstFav.click();
      results.studioAfterFirstUnstar = document.activeElement.dataset.fav || document.activeElement.tagName;
      const lastFav = tiers.querySelector('[data-fav="sakhiya-2-femto"]');
      lastFav.focus();
      lastFav.click();
      results.studioAfterLastUnstarIsReset = Boolean(document.activeElement.dataset.resetVoiceFilters);
      results.studioAfterLastUnstarTag = document.activeElement.tagName;
      results.studioFavMenuOpen = menu.open;

      // 3. Models Reset filters and Favorites un-starring focus
      location.hash = '#models';
      const modelList = document.getElementById('modelList');
      const modelSearch = document.getElementById('modelSearch');
      modelSearch.value = 'no-match-xyz';
      modelSearch.dispatchEvent(new Event('input', { bubbles: true }));
      const resetModel = modelList.querySelector('[data-reset-model-filters]');
      resetModel.focus();
      resetModel.click();
      results.modelResetId = document.activeElement.id || document.activeElement.tagName;

      modelList.querySelector('[data-fav="sakhiya-laya-en"]').click();
      modelList.querySelector('[data-fav="sakhiya-2-femto"]').click();
      document.querySelector('#modelControls [data-model-filter="favorites"]').click();
      const mFirst = modelList.querySelector('[data-fav="sakhiya-laya-en"]');
      mFirst.focus();
      mFirst.click();
      results.modelAfterFirstUnstar = document.activeElement.dataset.fav || document.activeElement.tagName;
      const mLast = modelList.querySelector('[data-fav="sakhiya-2-femto"]');
      mLast.focus();
      mLast.click();
      results.modelAfterLastUnstarIsReset = Boolean(document.activeElement.dataset.resetModelFilters);
      results.modelAfterLastUnstarTag = document.activeElement.tagName;

      return results;
    })()`);

    assert.notEqual(focusChecks.voiceResetTag, "BODY", "Browser: Studio Reset filters must not drop focus to BODY");
    assert.equal(focusChecks.voiceResetInTiers, true, "Browser: Studio Reset filters must focus a control inside #tiers");
    assert.equal(focusChecks.voiceResetMenuOpen, true, "Browser: Studio Reset filters must keep #voiceMenu open");
    assert.equal(focusChecks.studioAfterFirstUnstar, "sakhiya-2-femto", "Browser: un-starring first Studio favorite must focus next favorite");
    assert.equal(focusChecks.studioAfterLastUnstarIsReset, true, "Browser: un-starring last Studio favorite must focus Reset filters");
    assert.notEqual(focusChecks.studioAfterLastUnstarTag, "BODY");
    assert.equal(focusChecks.studioFavMenuOpen, true, "Browser: un-starring Studio favorite must keep #voiceMenu open");
    assert.equal(focusChecks.modelResetId, "modelSearch", "Browser: Models Reset filters must focus #modelSearch");
    assert.equal(focusChecks.modelAfterFirstUnstar, "sakhiya-2-femto", "Browser: un-starring first Models favorite must focus next favorite");
    assert.equal(focusChecks.modelAfterLastUnstarIsReset, true, "Browser: un-starring last Models favorite must focus Reset filters");
    assert.notEqual(focusChecks.modelAfterLastUnstarTag, "BODY");
  } finally {
    if (ws && ws.readyState === WebSocket.OPEN) ws.close();
    const exited = new Promise(resolve => {
      if (chrome.exitCode !== null || chrome.killed) return resolve();
      chrome.once("exit", resolve);
      setTimeout(resolve, 2000);
    });
    chrome.kill("SIGKILL");
    await exited;
    server.close();
    try { fs.rmSync(userDataDir, { recursive: true, force: true, maxRetries: 3 }); } catch {}
  }
}

await runBrowserLayoutAndFocusChecks();

console.log("PASS: voice picker language filters, search, favorites persistence, empty-state reset, popover keyboard, focus recovery, and browser layout tests succeeded.");
