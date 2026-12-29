#!/usr/bin/env node
// Regression tests for Studio ARIA grid voice rows, row-aware popover navigation,
// Examples menu ARIA roles, and unified Dictionary Export dismissal.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DOCS = path.resolve(__dirname, "..", "docs");
const INDEX_HTML = fs.readFileSync(path.join(DOCS, "index.html"), "utf-8");
const M3E_JS = fs.readFileSync(path.join(DOCS, "m3e.js"), "utf-8");
const STUDIO_JS = fs.readFileSync(path.join(DOCS, "studio.js"), "utf-8");

// 1. Static HTML & studio.js checks
{
  assert.match(INDEX_HTML, /<div class="(?:pop|tiers-list)" id="tiers" role="grid" aria-label="Voice model"><\/div>/,
    "#tiers must declare role=\"grid\" with aria-label=\"Voice model\"");
  assert.doesNotMatch(INDEX_HTML, /id="tiers"[^>]*role="radiogroup"/,
    "#tiers must no longer declare role=\"radiogroup\"");
  assert.match(INDEX_HTML, /<div class="pop" id="presets" role="menu" aria-label="Example prompts"><\/div>/,
    "#presets must declare role=\"menu\" and aria-label=\"Example prompts\"");
  assert.doesNotMatch(STUDIO_JS, /if\s*\(\s*dictExportMenu\s*\)\s*\{\s*document\.addEventListener/,
    "docs/studio.js must not register duplicate document-level listeners for #dictExportMenu");
}

// 2. Interactive DOM harness for m3e.js popover behavior
function createM3eEnv({ mobile = false } = {}) {
  let activeElement = null;
  const docListeners = new Map();

  class MockClassList {
    constructor(initial = "") { this._set = new Set(String(initial).split(/\s+/).filter(Boolean)); }
    add(...cs) { cs.forEach(c => this._set.add(c)); }
    remove(...cs) { cs.forEach(c => this._set.delete(c)); }
    contains(c) { return this._set.has(c); }
  }

  class MockEl {
    constructor(tag, className = "") {
      this.tagName = tag.toUpperCase();
      this._className = className;
      this.classList = new MockClassList(className);
      this.id = "";
      this.attributes = {};
      this.children = [];
      this.parentElement = null;
      this.hidden = false;
      this.disabled = false;
      this.open = false;
      this.nodeType = 1;
    }
    get className() { return this._className; }
    set className(v) { this._className = String(v || ""); this.classList = new MockClassList(this._className); }
    setAttribute(k, v) { this.attributes[k] = String(v); }
    getAttribute(k) { return this.attributes[k] ?? null; }
    removeAttribute(k) { delete this.attributes[k]; }
    appendChild(c) { c.parentElement = this; this.children.push(c); return c; }
    contains(node) { return node === this || this.children.some(c => c.contains(node)); }
    focus() { activeElement = this; }
    matches(sel) {
      for (const part of sel.split(",").map(s => s.trim())) {
        if (this._matchesSingle(part)) return true;
      }
      return false;
    }
    _matchesSingle(sel) {
      if (sel === "details.menu") return this.tagName === "DETAILS" && this.classList.contains("menu");
      if (sel === "details.menu[open]") return this.tagName === "DETAILS" && this.classList.contains("menu") && this.open;
      if (sel === "details.menu[open] > .pop") {
        return this.classList.contains("pop") && this.parentElement && this.parentElement._matchesSingle("details.menu[open]");
      }
      if (sel === ":scope > .pop") return this.classList.contains("pop");
      if (sel === ".opt") return this.classList.contains("opt");
      if (sel === '[role="row"]') return this.attributes.role === "row";
      if (sel === '[role="gridcell"]') return this.attributes.role === "gridcell";
      if (sel === "summary") return this.tagName === "SUMMARY";
      if (sel === "button:not([disabled])") return this.tagName === "BUTTON" && !this.disabled;
      if (sel === "[href]") return "href" in this.attributes;
      if (sel === "input:not([disabled])") return this.tagName === "INPUT" && !this.disabled;
      if (sel === "select:not([disabled])") return this.tagName === "SELECT" && !this.disabled;
      if (sel === "textarea:not([disabled])") return this.tagName === "TEXTAREA" && !this.disabled;
      if (sel === '[tabindex]:not([tabindex="-1"])') return "tabindex" in this.attributes && this.attributes.tabindex !== "-1";
      if (sel === ".m3-slider>input") return false;
      return false;
    }
    closest(sel) {
      let cur = this;
      while (cur) {
        if (cur.matches(sel)) return cur;
        cur = cur.parentElement;
      }
      return null;
    }
    querySelectorAll(sel) {
      if (sel === ":scope > .pop") return this.children.filter(c => c.classList.contains("pop"));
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
    querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  }

  const root = new MockEl("div");

  // Build #voiceMenu with 3 ARIA grid rows (voice + preview)
  const voiceMenu = new MockEl("details", "menu voice-menu");
  voiceMenu.id = "voiceMenu";
  const voiceSummary = new MockEl("summary", "state");
  const tiers = new MockEl("div", "pop");
  tiers.id = "tiers";
  tiers.setAttribute("role", "grid");
  voiceMenu.appendChild(voiceSummary);
  voiceMenu.appendChild(tiers);
  const voiceRows = [];
  for (let i = 0; i < 3; i++) {
    const row = new MockEl("div", "tier-row");
    row.setAttribute("role", "row");
    row.setAttribute("aria-selected", String(i === 1));
    const c1 = new MockEl("div", "tier-cell tier-cell-voice");
    c1.setAttribute("role", "gridcell");
    const opt = new MockEl("button", "opt");
    opt.id = `voice-${i}`;
    if (i === 1) opt.setAttribute("aria-current", "true");
    c1.appendChild(opt);
    const c2 = new MockEl("div", "tier-cell tier-cell-preview");
    c2.setAttribute("role", "gridcell");
    const prev = new MockEl("button", "icon-btn xs voice-preview-btn");
    prev.id = `preview-${i}`;
    c2.appendChild(prev);
    row.appendChild(c1);
    row.appendChild(c2);
    tiers.appendChild(row);
    voiceRows.push({ row, opt, prev });
  }
  root.appendChild(voiceMenu);

  // Build #dictExportMenu with 2 menuitem buttons
  const dictExportMenu = new MockEl("details", "menu dict-export-menu");
  dictExportMenu.id = "dictExportMenu";
  const dictSummary = new MockEl("summary", "btn xs quiet");
  const dictPop = new MockEl("div", "pop");
  dictPop.setAttribute("role", "menu");
  const dictJson = new MockEl("button", "opt");
  dictJson.id = "dictExportJson";
  dictJson.setAttribute("role", "menuitem");
  const dictTxt = new MockEl("button", "opt");
  dictTxt.id = "dictExportTxt";
  dictTxt.setAttribute("role", "menuitem");
  dictPop.appendChild(dictJson);
  dictPop.appendChild(dictTxt);
  dictExportMenu.appendChild(dictSummary);
  dictExportMenu.appendChild(dictPop);
  root.appendChild(dictExportMenu);

  const outsideEl = new MockEl("button");
  root.appendChild(outsideEl);

  const document = {
    documentElement: root,
    get activeElement() { return activeElement; },
    createElement: tag => new MockEl(tag),
    querySelectorAll: sel => root.querySelectorAll(sel),
    querySelector: sel => root.querySelector(sel),
    addEventListener(type, fn) {
      if (!docListeners.has(type)) docListeners.set(type, []);
      docListeners.get(type).push(fn);
    },
    dispatchEvent(ev) {
      for (const fn of (docListeners.get(ev.type) || [])) fn(ev);
    },
  };

  class DummyEl {}
  const ctx = {
    document,
    console,
    HTMLElement: DummyEl,
    HTMLInputElement: { prototype: Object.defineProperty({}, "value", { get() { return ""; }, set() {}, configurable: true }) },
    MutationObserver: class { observe() {} },
    ResizeObserver: class { observe() {} },
    customElements: { define() {} },
    matchMedia: q => ({ matches: q.includes("599px") ? mobile : false, addEventListener() {} }),
    addEventListener() {},
    removeEventListener() {},
  };
  ctx.window = ctx;
  vm.createContext(ctx);
  vm.runInContext(M3E_JS, ctx, { filename: "docs/m3e.js" });

  const dispatchKey = (key, target = activeElement) => {
    let prevented = false;
    document.dispatchEvent({ type: "keydown", key, target, preventDefault() { prevented = true; } });
    return prevented;
  };

  return {
    document,
    voiceMenu,
    voiceSummary,
    voiceRows,
    dictExportMenu,
    dictSummary,
    dictJson,
    dictTxt,
    outsideEl,
    getActive: () => activeElement,
    dispatchKey,
  };
}

// Test A: Opening #voiceMenu focuses active voice via aria-current="true", row-aware Arrow navigation works
{
  const env = createM3eEnv();
  env.voiceMenu.open = true;
  env.document.dispatchEvent({ type: "toggle", target: env.voiceMenu });
  assert.equal(env.getActive(), env.voiceRows[1].opt,
    "Opening #voiceMenu must focus the active voice button marked aria-current=\"true\"");

  // ArrowRight moves from voice button to that row's preview button
  assert.equal(env.dispatchKey("ArrowRight"), true);
  assert.equal(env.getActive(), env.voiceRows[1].prev,
    "ArrowRight from row 1 voice button must focus row 1 preview button");

  // ArrowDown from row 1 preview button focuses row 2 preview button (not row 0 voice!)
  assert.equal(env.dispatchKey("ArrowDown"), true);
  assert.equal(env.getActive(), env.voiceRows[2].prev,
    "ArrowDown from row 1 preview button must focus row 2 preview button");

  // ArrowUp from row 2 preview button focuses row 1 preview button, then row 0 preview button
  assert.equal(env.dispatchKey("ArrowUp"), true);
  assert.equal(env.getActive(), env.voiceRows[1].prev);
  assert.equal(env.dispatchKey("ArrowUp"), true);
  assert.equal(env.getActive(), env.voiceRows[0].prev);

  // End and Home stay in the preview column
  assert.equal(env.dispatchKey("End"), true);
  assert.equal(env.getActive(), env.voiceRows[2].prev);
  assert.equal(env.dispatchKey("Home"), true);
  assert.equal(env.getActive(), env.voiceRows[0].prev);

  // ArrowLeft returns focus from preview button to voice button in the same row
  assert.equal(env.dispatchKey("ArrowLeft"), true);
  assert.equal(env.getActive(), env.voiceRows[0].opt);

  // ArrowDown from voice column moves to next row's voice button
  assert.equal(env.dispatchKey("ArrowDown"), true);
  assert.equal(env.getActive(), env.voiceRows[1].opt);

  // If a target row's preview button is disabled, ArrowDown from preview falls back to that row's voice button
  env.voiceRows[2].prev.disabled = true;
  env.voiceRows[1].prev.focus();
  assert.equal(env.dispatchKey("ArrowDown"), true);
  assert.equal(env.getActive(), env.voiceRows[2].opt);

  // Escape closes #voiceMenu and restores focus to #voiceMenu > summary
  assert.equal(env.dispatchKey("Escape"), true);
  assert.equal(env.voiceMenu.open, false);
  assert.equal(env.getActive(), env.voiceSummary);
}

// Test B: #dictExportMenu flat menu navigation, outside click, and Escape via shared m3e.js handler
{
  const env = createM3eEnv();
  env.dictExportMenu.open = true;
  env.document.dispatchEvent({ type: "toggle", target: env.dictExportMenu });
  assert.equal(env.getActive(), env.dictJson);

  assert.equal(env.dispatchKey("ArrowDown"), true);
  assert.equal(env.getActive(), env.dictTxt);

  // ArrowLeft/ArrowRight are ignored in flat menus
  assert.equal(env.dispatchKey("ArrowRight"), false);
  assert.equal(env.getActive(), env.dictTxt);

  // Escape closes #dictExportMenu and restores focus to summary
  assert.equal(env.dispatchKey("Escape"), true);
  assert.equal(env.dictExportMenu.open, false);
  assert.equal(env.getActive(), env.dictSummary);

  // Outside click closes #dictExportMenu
  env.dictExportMenu.open = true;
  env.document.dispatchEvent({ type: "click", target: env.outsideEl });
  assert.equal(env.dictExportMenu.open, false);
}

console.log("PASS: ARIA grid voice rows, row-aware popover navigation, Examples menu roles, and unified Dictionary Export dismissal tests succeeded.");
