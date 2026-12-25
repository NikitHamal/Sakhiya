#!/usr/bin/env node
// Regression tests verifying docs/compare.js loads audio strictly on demand
// without eager MP3 preloading or an unused Audio cache.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DOCS = path.resolve(__dirname, "..", "docs");

const COMPARE_JS = fs.readFileSync(path.join(DOCS, "compare.js"), "utf-8");
const COMPARE_HTML = fs.readFileSync(path.join(DOCS, "compare.html"), "utf-8");
const MANIFEST_JSON = JSON.parse(fs.readFileSync(path.join(DOCS, "compare", "manifest.json"), "utf-8"));
const TIERS_JSON = JSON.parse(fs.readFileSync(path.join(DOCS, "tiers.json"), "utf-8"));
const PEAKS_JSON = JSON.parse(fs.readFileSync(path.join(DOCS, "compare", "peaks.json"), "utf-8"));

async function flush(turns = 10) {
  for (let i = 0; i < turns; i++) {
    await new Promise(r => setImmediate(r));
  }
}

class MockClassList {
  constructor(owner) {
    this._owner = owner;
    this._set = new Set();
  }
  _syncFromClassName(str) {
    this._set = new Set(String(str || "").split(/\s+/).filter(Boolean));
  }
  _syncToClassName() {
    this._owner._className = [...this._set].join(" ");
  }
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
    this._parts = new Map();
  }
  get className() { return this._className; }
  set className(v) {
    this._className = String(v || "");
    this.classList._syncFromClassName(this._className);
  }
  get innerHTML() { return this._innerHTML; }
  set innerHTML(v) {
    this._innerHTML = String(v);
    this._parts.clear();
    if (!v) {
      this.children = [];
      return;
    }
    // Synthesize the sub-elements compare.js queries inside rendered cards and score box.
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
      const fill = new MockElement("div");
      fill.className = "track-fill";
      track.appendChild(fill);

      const cur = new MockElement("span");
      cur.className = "t-cur";
      cur.textContent = "0:00";

      this._parts.set(".play-btn", playBtn);
      this._parts.set(".play-btn .ms", icon);
      this._parts.set(".track", track);
      this._parts.set(".track-fill", fill);
      this._parts.set(".t-cur", cur);
    }
    if (this._innerHTML.includes('id="revealBtn"')) {
      const btn = new MockElement("button");
      btn.id = "revealBtn";
      this._parts.set("#revealBtn", btn);
    }
    if (this._innerHTML.includes('id="clearVotes"')) {
      const btn = new MockElement("button");
      btn.id = "clearVotes";
      this._parts.set("#clearVotes", btn);
    }
  }
  get lastElementChild() {
    return this.children[this.children.length - 1] || null;
  }
  setAttribute(k, v) { this.attributes[k] = String(v); }
  getAttribute(k) { return this.attributes[k] ?? null; }
  removeAttribute(k) { delete this.attributes[k]; }
  focus() {}
  contains(node) {
    if (!node) return false;
    if (node === this) return true;
    return this.children.some(c => c.contains(node)) || [...this._parts.values()].some(p => p.contains(node));
  }
  appendChild(child) {
    child.parentElement = this;
    this.children.push(child);
    return child;
  }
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
  click() {
    if (typeof this.onclick === "function") this.onclick({ target: this });
  }
  closest() { return null; }
}

function createCompareEnv() {
  const audioInstances = [];
  const srcAssignments = [];
  const fetchedUrls = [];
  const timers = [];
  const docListeners = new Map();

  class MockAudio {
    constructor() {
      this._src = "";
      this.preload = "";
      this.loop = false;
      this.paused = true;
      this.currentTime = 0;
      this.duration = NaN;
      this.playCalls = 0;
      this.pauseCalls = 0;
      this._listeners = new Map();
      audioInstances.push(this);
    }
    get src() { return this._src; }
    set src(url) {
      this._src = String(url);
      this.duration = NaN;
      this.currentTime = 0;
      srcAssignments.push({ instance: this, url: this._src });
    }
    play() {
      this.paused = false;
      this.playCalls++;
      return Promise.resolve();
    }
    pause() {
      this.paused = true;
      this.pauseCalls++;
    }
    addEventListener(type, fn, opts) {
      if (!this._listeners.has(type)) this._listeners.set(type, []);
      this._listeners.get(type).push({ fn, once: Boolean(opts && opts.once) });
    }
    removeEventListener(type, fn) {
      const list = this._listeners.get(type);
      if (!list) return;
      this._listeners.set(type, list.filter(item => item.fn !== fn));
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
  function makeButtonWithIcon(id, label) {
    const btn = new MockElement("button");
    btn.id = id;
    const icon = new MockElement("span");
    icon.className = "ms";
    const text = new MockElement("span");
    text.textContent = label;
    btn.appendChild(icon);
    btn.appendChild(text);
    return btn;
  }

  const ids = [
    "langNe", "langEn", "langBi", "modeAll", "modeDuel", "cats", "sentText",
    "prevSent", "nextSent", "sentCounter", "loopBtn", "viewAll", "grid",
    "viewDuel", "pickerGroup", "pickA", "pickB", "blindBanner", "shuffleBtn",
    "duelCards", "voteA", "voteTie", "voteB", "scoreBox", "kbdPlayHint",
    "compareStatus",
  ];
  for (const id of ids) {
    const el = new MockElement(id.startsWith("pick") ? "select" : "div");
    el.id = id;
    byId.set("#" + id, el);
  }
  byId.set("#playSeq", makeButtonWithIcon("playSeq", "Play All"));
  byId.set("#blindBtn", makeButtonWithIcon("blindBtn", "Blind Test"));

  const document = {
    activeElement: { tagName: "BODY", closest: () => null },
    createElement: tag => new MockElement(tag),
    querySelector(sel) {
      if (byId.has(sel)) return byId.get(sel);
      return null;
    },
    querySelectorAll(sel) {
      const grid = byId.get("#grid");
      const duel = byId.get("#duelCards");
      if (sel === "#grid .mcard[data-key]") {
        return grid.children.filter(c => c.dataset.key);
      }
      if (sel === "#duelCards .duel-card[data-key]") {
        return duel.children.filter(c => c.dataset.key);
      }
      if (sel === "[data-key]") {
        return [...grid.children, ...duel.children].filter(c => c.dataset.key);
      }
      return [];
    },
    addEventListener(type, fn) {
      if (!docListeners.has(type)) docListeners.set(type, []);
      docListeners.get(type).push(fn);
    },
  };

  async function mockFetch(url) {
    const u = String(url);
    fetchedUrls.push(u);
    if (u === "compare/manifest.json") return { ok: true, async json() { return structuredClone(MANIFEST_JSON); } };
    if (u === "tiers.json") return { ok: true, async json() { return structuredClone(TIERS_JSON); } };
    if (u === "compare/peaks.json" || u.startsWith("compare/peaks.json?")) return { ok: true, async json() { return structuredClone(PEAKS_JSON); } };
    throw new Error(`Unexpected fetch URL: ${u}`);
  }

  let nextRaf = 1;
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
    isFinite,
    encodeURIComponent,
    Audio: MockAudio,
    fetch: mockFetch,
    document,
    requestAnimationFrame: () => nextRaf++,
    cancelAnimationFrame: () => {},
    setTimeout(fn, delay) {
      timers.push({ fn, delay });
      return timers.length;
    },
  };
  sandbox.window = sandbox;
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(COMPARE_JS, sandbox, { filename: "compare.js" });

  function dispatchKeydown(key, code = "") {
    const listeners = docListeners.get("keydown") || [];
    const ev = {
      key,
      code,
      ctrlKey: false,
      metaKey: false,
      altKey: false,
      preventDefault() {},
      target: { closest: () => null },
    };
    for (const fn of listeners) fn(ev);
  }

  return {
    sandbox,
    document,
    byId,
    audioInstances,
    srcAssignments,
    fetchedUrls,
    timers,
    dispatchKeydown,
  };
}

// 1. Verify compare.html cache-busting query string was bumped past v=126
assert.ok(
  !/compare\.js\?v=126\b/.test(COMPARE_HTML),
  "docs/compare.html must bump compare.js query string past v=126"
);
const vMatch = COMPARE_HTML.match(/compare\.js\?v=(\d+)\b/);
assert.ok(
  vMatch && Number(vMatch[1]) >= 127,
  "docs/compare.html must reference compare.js?v=127 or newer"
);

// 2. Initial load + sentence/language/mode switches create zero extra Audio objects and zero MP3 src assignments
{
  const env = createCompareEnv();
  await flush(20);

  assert.equal(env.audioInstances.length, 1, "Initial load must create only the single shared Audio instance");
  assert.equal(env.srcAssignments.length, 0, "Initial load must not assign any MP3 URL to Audio.src before playback");
  assert.equal(
    env.fetchedUrls.filter(u => u.includes(".mp3")).length,
    0,
    "Initial load must not fetch any MP3 URLs"
  );

  const grid = env.byId.get("#grid");
  assert.ok(grid.children.length >= 6, `Expected >= 6 Nepali model cards on initial load, got ${grid.children.length}`);

  // Browse through sentences using next/prev buttons and category chips
  env.byId.get("#nextSent").click();
  env.byId.get("#nextSent").click();
  env.byId.get("#prevSent").click();
  const cats = env.byId.get("#cats").children;
  assert.ok(cats.length >= 10, "Expected Nepali sentence category chips");
  cats[cats.length - 1].click(); // Longest sentence ("long")

  // Switch across Nepali, English, and Bilingual tabs and verify model counts, A/B duel availability, and valid BCP 47 lang
  assert.equal(grid.children.length, 8, `Expected 8 Nepali-capable model cards (6 Nepali + 2 bilingual), got ${grid.children.length}`);
  assert.equal(env.byId.get("#sentText").lang, "ne");
  assert.equal(env.byId.get("#modeDuel").hidden, false);

  env.byId.get("#langEn").click();
  assert.equal(grid.children.length, 3, `Expected 3 English-capable model cards (1 English + 2 bilingual), got ${grid.children.length}`);
  assert.equal(env.byId.get("#sentText").lang, "en");
  assert.equal(env.byId.get("#modeDuel").hidden, false);

  env.byId.get("#langBi").click();
  assert.equal(grid.children.length, 2, `Expected 2 Bilingual model cards, got ${grid.children.length}`);
  assert.notEqual(env.byId.get("#sentText").lang, "ne-en", "#sentText must never emit invalid BCP 47 lang='ne-en'");
  assert.ok(["ne", "en"].includes(env.byId.get("#sentText").lang), "Bilingual #sentText must use a valid BCP 47 lang");
  assert.equal(env.byId.get("#modeDuel").hidden, false, "A/B test must be enabled on the Bilingual tab");
  env.byId.get("#modeDuel").click();
  assert.equal(env.byId.get("#duelCards").children.length, 2, "Bilingual A/B duel must render 2 candidate cards");
  assert.notEqual(env.byId.get("#sentText").lang, "ne-en", "Duel mode #sentText must never emit invalid BCP 47 lang='ne-en'");
  env.byId.get("#modeAll").click();

  env.byId.get("#langNe").click();
  env.byId.get("#modeDuel").click();
  env.byId.get("#modeAll").click();

  assert.equal(env.audioInstances.length, 1, "Browsing sentences, languages, and modes must create 0 extra Audio objects");
  assert.equal(env.srcAssignments.length, 0, "Browsing sentences, languages, and modes must assign 0 MP3 URLs before playback");

  const sharedAudio = env.audioInstances[0];

  // 3. Play button click assigns the expected clip URL on shared audio and toggles pause/resume
  const firstCard = grid.children[0];
  const expectedFirstUrl = firstCard.dataset.url;
  assert.ok(expectedFirstUrl.startsWith("compare/") && expectedFirstUrl.includes(".mp3?v="), `Unexpected clip URL: ${expectedFirstUrl}`);

  firstCard.querySelector(".play-btn").click();
  assert.equal(env.audioInstances.length, 1, "Playing a clip must reuse the shared Audio instance");
  assert.equal(env.srcAssignments.length, 1, "Clicking play must assign exactly 1 MP3 URL");
  assert.equal(sharedAudio.src, expectedFirstUrl);
  assert.equal(sharedAudio.paused, false);

  // Clicking the same play button again pauses without reassigning src
  firstCard.querySelector(".play-btn").click();
  assert.equal(sharedAudio.paused, true);
  assert.equal(env.srcAssignments.length, 1);

  // Clicking again resumes without reassigning src
  firstCard.querySelector(".play-btn").click();
  assert.equal(sharedAudio.paused, false);
  assert.equal(env.srcAssignments.length, 1);

  // 4. Seek bar click on another card loads on demand and honors pendingSeek on loadedmetadata
  const secondCard = grid.children[1];
  const expectedSecondUrl = secondCard.dataset.url;
  const secondTrack = secondCard.querySelector(".track");
  secondTrack.onclick({ clientX: 200 }); // left=100, width=200 => frac=0.5

  assert.equal(env.audioInstances.length, 1);
  assert.equal(sharedAudio.src, expectedSecondUrl);
  assert.equal(sharedAudio.currentTime, 0, "currentTime stays 0 until metadata loads");

  sharedAudio.duration = 4.0;
  sharedAudio.emit("loadedmetadata");
  assert.equal(sharedAudio.currentTime, 2.0, "pendingSeek must apply seek fraction when loadedmetadata fires");

  // Subsequent seek on the already-loaded active card updates currentTime directly
  secondTrack.onclick({ clientX: 150 }); // frac=0.25
  assert.equal(sharedAudio.currentTime, 1.0);

  // 5. Keyboard shortcuts: number keys play the corresponding model, Space pauses/resumes, ArrowRight switches sentence without preloading
  const thirdCard = grid.children[2];
  const expectedThirdUrl = thirdCard.dataset.url;
  env.dispatchKeydown("3");
  assert.equal(sharedAudio.src, expectedThirdUrl);
  assert.equal(sharedAudio.paused, false);

  env.dispatchKeydown(" ", "Space");
  assert.equal(sharedAudio.paused, true);
  env.dispatchKeydown(" ", "Space");
  assert.equal(sharedAudio.paused, false);

  const srcCountBeforeNav = env.srcAssignments.length;
  env.dispatchKeydown("ArrowRight");
  assert.equal(sharedAudio.paused, true, "ArrowRight stops playback");
  assert.equal(env.srcAssignments.length, srcCountBeforeNav, "ArrowRight sentence switch must not preload any MP3s");
  assert.equal(env.audioInstances.length, 1);

  // 6. Play All assigns first card's clip URL and advances to second card after ended
  const nextSentenceCards = env.byId.get("#grid").children;
  const seqFirstUrl = nextSentenceCards[0].dataset.url;
  const seqSecondUrl = nextSentenceCards[1].dataset.url;

  env.byId.get("#playSeq").click();
  assert.equal(sharedAudio.src, seqFirstUrl, "Play All must start with the first card's clip URL");
  assert.equal(sharedAudio.paused, false);

  sharedAudio.emit("ended");
  assert.equal(env.timers.length, 1, "Play All should schedule the next card after ended");
  env.timers.shift().fn();
  assert.equal(sharedAudio.src, seqSecondUrl, "Play All must advance to the second card's clip URL");
  assert.equal(env.audioInstances.length, 1, "Play All must never allocate additional Audio objects");

  // 7. A/B duel mode keyboard shortcuts (a/b) and Play A & B
  env.byId.get("#modeDuel").click();
  const duelCards = env.byId.get("#duelCards").children;
  assert.equal(duelCards.length, 2);
  env.dispatchKeydown("b");
  assert.equal(sharedAudio.src, duelCards[1].dataset.url);
  env.dispatchKeydown("a");
  assert.equal(sharedAudio.src, duelCards[0].dataset.url);
  assert.equal(env.audioInstances.length, 1);
}

console.log("PASS: compare.js on-demand audio loading regression tests succeeded.");
