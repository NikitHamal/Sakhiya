// Unit and regression tests for Studio localStorage draft persistence, clear-text undo recovery,
// and history restoreTake draft syncing.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { setImmediate as flush } from 'node:timers/promises';

const source = name => readFileSync(new URL('../docs/' + name, import.meta.url), 'utf8');
const tiersDoc = JSON.parse(source('tiers.json'));
const DRAFT_KEY = 'sakhiya-studio-draft-v1';

class FakeClassList {
  constructor(initial = '') {
    this._set = new Set(String(initial).split(/\s+/).filter(Boolean));
  }
  add(...names) { names.forEach(n => this._set.add(n)); }
  remove(...names) { names.forEach(n => this._set.delete(n)); }
  contains(name) { return this._set.has(name); }
  toggle(name, force) {
    if (force === undefined) {
      if (this._set.has(name)) { this._set.delete(name); return false; }
      this._set.add(name); return true;
    }
    if (force) this._set.add(name);
    else this._set.delete(name);
    return !!force;
  }
}

class FakeElement {
  constructor(tag, id = '', className = '') {
    this.tagName = String(tag || 'div').toUpperCase();
    this.id = id;
    this.className = className;
    this.classList = new FakeClassList(className);
    this.children = [];
    this.parentNode = null;
    this.dataset = {};
    this.attributes = new Map();
    this.listeners = new Map();
    this._value = '';
    this.textContent = '';
    this._innerHTML = '';
    this.hidden = false;
    this.disabled = false;
    this.open = false;
    this.lang = '';
    this.placeholder = '';
    this.focused = false;
    this.selected = false;
    this.onclick = null;
    this.oninput = null;
    this.onchange = null;
    this.onkeydown = null;
  }
  get value() { return this._value; }
  set value(v) { this._value = String(v); }
  get innerHTML() { return this._innerHTML; }
  set innerHTML(val) {
    this._innerHTML = String(val);
    this.children = [];
    // Parse slider rows created by app.js so querySelector('#r_<k>') / querySelector('input') work
    const sliderMatch = this._innerHTML.match(/id="r_([a-z]+)"\s+min="([^"]+)"\s+max="([^"]+)"\s+step="([^"]+)"\s+value="([^"]+)"/);
    if (sliderMatch) {
      const [, key, lo, hi, step, def] = sliderMatch;
      const input = new FakeElement('input', 'r_' + key);
      input.type = 'range';
      input.min = lo;
      input.max = hi;
      input.step = step;
      input.value = def;
      const labelVal = new FakeElement('b', 'v_' + key);
      this.appendChild(input);
      this.appendChild(labelVal);
    }
    const tryMatch = this._innerHTML.match(/data-try="([^"]+)"/);
    if (tryMatch) {
      const btn = new FakeElement('button');
      btn.dataset.try = tryMatch[1];
      this.appendChild(btn);
    }
  }
  get lastElementChild() { return this.children.length ? this.children[this.children.length - 1] : null; }
  appendChild(child) {
    child.parentNode = this;
    this.children.push(child);
    return child;
  }
  append(...nodes) { nodes.forEach(n => this.appendChild(n)); }
  remove() {
    if (!this.parentNode) return;
    const idx = this.parentNode.children.indexOf(this);
    if (idx >= 0) this.parentNode.children.splice(idx, 1);
    this.parentNode = null;
  }
  setAttribute(k, v) { this.attributes.set(k, String(v)); }
  getAttribute(k) { return this.attributes.has(k) ? this.attributes.get(k) : null; }
  removeAttribute(k) { this.attributes.delete(k); }
  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, new Set());
    this.listeners.get(type).add(fn);
  }
  removeEventListener(type, fn) {
    const s = this.listeners.get(type);
    if (s) s.delete(fn);
  }
  dispatchEvent(ev) {
    const event = Object.assign({ target: this, currentTarget: this, preventDefault() {} }, ev);
    const handler = this['on' + event.type];
    if (typeof handler === 'function') handler(event);
    const s = this.listeners.get(event.type);
    if (s) {
      for (const fn of [...s]) fn(event);
    }
    return true;
  }
  click() {
    if (typeof this.onclick === 'function') this.onclick({ target: this, currentTarget: this, preventDefault() {} });
    const s = this.listeners.get('click');
    if (s) {
      for (const fn of [...s]) fn({ target: this, currentTarget: this, preventDefault() {} });
    }
  }
  focus() { this.focused = true; }
  select() { this.selected = true; }
  setSelectionRange() { this.selected = true; }
  contains(node) {
    if (node === this) return true;
    return this.children.some(c => c.contains(node));
  }
  closest(sel) {
    let cur = this;
    while (cur) {
      if (sel.startsWith('.') && cur.classList.contains(sel.slice(1))) return cur;
      if (sel.startsWith('[') && sel.includes('role="tablist"') && cur.getAttribute('role') === 'tablist') return cur;
      cur = cur.parentNode;
    }
    return null;
  }
  querySelector(sel) {
    if (sel === 'input') return this._find(n => n.tagName === 'INPUT');
    if (sel === 'button') return this._find(n => n.tagName === 'BUTTON');
    if (sel === 'summary') return this._find(n => n.tagName === 'SUMMARY');
    if (sel === '.ms') return this._find(n => n.classList.contains('ms'));
    if (sel === '[data-try]') return this._find(n => 'try' in n.dataset);
    if (sel === '.onnx-toggle') return null;
    if (sel === '.onnx-files') return null;
    if (sel.startsWith('#')) return this._find(n => n.id === sel.slice(1));
    if (sel.startsWith('.')) return this._find(n => n.classList.contains(sel.slice(1)));
    return null;
  }
  querySelectorAll(sel) {
    const out = [];
    const walk = n => {
      for (const c of n.children) {
        if (sel.startsWith('.') && c.classList.contains(sel.slice(1))) out.push(c);
        walk(c);
      }
    };
    walk(this);
    return out;
  }
  _find(pred) {
    for (const c of this.children) {
      if (pred(c)) return c;
      const deep = c._find(pred);
      if (deep) return deep;
    }
    return null;
  }
}

function createMemoryStorage(initial = {}) {
  const store = new Map(Object.entries(initial));
  return {
    getItem(k) { return store.has(k) ? store.get(k) : null; },
    setItem(k, v) { store.set(String(k), String(v)); },
    removeItem(k) { store.delete(String(k)); },
    clear() { store.clear(); },
    _store: store,
  };
}

function createStudioEnv({ storage, execCommand, loadStudio = false, historyItems = [] } = {}) {
  const root = new FakeElement('div', 'root');
  const byId = new Map();
  const reg = (tag, id, cls = '', parent = root) => {
    const node = new FakeElement(tag, id, cls);
    if (id) byId.set(id, node);
    parent.appendChild(node);
    return node;
  };

  const studioSec = reg('section', 'studio', 'on');
  const examples = reg('details', '', 'menu examples', studioSec);
  reg('summary', '', '', examples);
  reg('div', 'presets', 'pop', examples);
  reg('button', 'clearText', 'icon-btn xs', studioSec);
  reg('textarea', 'text', '', studioSec);
  const clearNotice = reg('div', 'clearNotice', 'clear-notice', studioSec);
  clearNotice.hidden = true;
  reg('p', 'clearNoticeText', '', clearNotice);
  reg('button', 'undoClear', 'btn xs tonal', clearNotice);
  const langNotice = reg('div', 'langNotice', 'lang-notice', studioSec);
  langNotice.hidden = true;
  reg('p', 'langNoticeText', '', langNotice);
  reg('button', 'switchNeVoice', 'btn xs tonal', langNotice);
  reg('button', 'tryEnExample', 'btn xs', langNotice);
  reg('p', 'msg', '', studioSec);
  const goBtn = reg('button', 'go', 'btn md filled', studioSec);
  reg('span', '', 'ms i-play_arrow', goBtn);
  reg('span', 'golbl', '', goBtn);
  const mdl = reg('span', 'mdl', '', studioSec);
  reg('i', '', '', mdl);
  const rtf = reg('span', 'rtf', '', studioSec);
  reg('i', '', '', rtf);
  reg('m3-wave', 'loadWave', '', studioSec);
  reg('span', 'count', '', studioSec);
  const player = reg('div', 'player', 'player', studioSec);
  player.hidden = true;
  const playerToggle = reg('button', 'playerToggle', '', player);
  reg('span', '', 'ms i-pause', playerToggle);
  reg('button', 'playerReplay', '', player);
  reg('m3-wave', 'playerWave', '', player);
  reg('input', 'playerScrub', '', player);
  reg('span', 'playerTime', '', player);
  reg('p', 'playerMeta', '', player);
  const exportSplit = reg('div', 'exportSplit', 'split-btn', player);
  const dl = reg('a', 'dl', 'btn tonal', exportSplit);
  reg('span', 'dlLbl', '', dl);
  reg('select', 'exportFmt', '', exportSplit);
  const devaPreview = reg('div', 'devaPreview', 'deva-preview', player);
  reg('span', 'devaPreviewLabel', 'deva-preview-lbl', devaPreview);
  reg('p', 'devaPreviewText', '', devaPreview);

  const tablist = reg('div', '', 'seg', studioSec);
  tablist.setAttribute('role', 'tablist');
  reg('button', 'tabSettings', 'on', tablist);
  reg('button', 'tabHistory', '', tablist);
  reg('span', 'historyCount', 'tab-badge', tablist);
  reg('div', 'settingsPanel', '', studioSec);
  const historyPanel = reg('div', 'historyPanel', '', studioSec);
  historyPanel.hidden = true;
  reg('p', 'historyNotice', '', historyPanel);
  reg('div', 'historyList', '', historyPanel);
  reg('span', 'historyUsage', '', historyPanel);
  reg('button', 'clearHistory', '', historyPanel);

  reg('span', 'voiceShape', 'shape', studioSec);
  reg('b', 'voiceName', '', studioSec);
  reg('small', 'voiceMeta', '', studioSec);
  reg('div', 'tiers', 'pop', studioSec);
  reg('div', 'primarySliders', '', studioSec);
  const controlHint = reg('p', 'controlHint', '', studioSec);
  controlHint.hidden = true;
  reg('button', 'reset', '', studioSec);
  reg('div', 'modelList', '', root);
  reg('div', 'storage', '', root);
  reg('span', 'storageTotal', '', root);
  reg('button', 'clearModels', '', root);

  const docListeners = new Map();
  const winListeners = new Map();
  const timers = new Map();
  let nextTimerId = 1;

  const document = {
    querySelector(sel) {
      if (sel.startsWith('#')) {
        const id = sel.slice(1);
        if (byId.has(id)) return byId.get(id);
        return root.querySelector(sel);
      }
      if (sel === '.examples') return examples;
      if (sel === '#go .ms') return goBtn.querySelector('.ms');
      return root.querySelector(sel);
    },
    createElement(tag) { return new FakeElement(tag); },
    addEventListener(type, fn) {
      if (!docListeners.has(type)) docListeners.set(type, new Set());
      docListeners.get(type).add(fn);
    },
    execCommand,
  };

  class FakeEvent {
    constructor(type) { this.type = type; }
  }

  const warmed = [];
  const ctx = vm.createContext({
    console, URL, Promise, Map, Set, Math, Number, String, Array, Object, JSON, Date, Blob, performance,
    Event: FakeEvent,
    document,
    location: { href: 'https://example.org/studio/', hash: '' },
    localStorage: storage,
    setTimeout(fn, ms) {
      const id = nextTimerId++;
      timers.set(id, { fn, ms });
      return id;
    },
    clearTimeout(id) { timers.delete(id); },
    requestAnimationFrame() { return 1; },
    cancelAnimationFrame() {},
    addEventListener(type, fn) {
      if (!winListeners.has(type)) winListeners.set(type, new Set());
      winListeners.get(type).add(fn);
    },
    fetch() {
      return Promise.resolve({ ok: true, async json() { return tiersDoc; } });
    },
    Sakhiya: {
      base: 'https://example.org/studio/',
      models: Object.fromEntries(tiersDoc.manifest_v1.models.map(m => [m.id, { bytes: m.size.bytes, label: m.label }])),
      warm(id) { warmed.push(id); },
      resolveModelUrls(base, id) { return [`${base}models/${id}/`]; },
      supportedExportFormats() { return { wav: true, mp3: true, opus: true }; },
    },
    MC: {
      supported: false,
      async list() { return []; },
      async clear() {},
    },
  });
  ctx.window = ctx;
  ctx.self = ctx;

  if (loadStudio) {
    ctx.SakhiyaHistory = {
      async init() { return { mode: 'idb' }; },
      async list() { return historyItems; },
      makeSnippet: t => String(t || '').trim().slice(0, 60),
      makeFilename: id => `sakhiya-${id}.wav`,
      formatBytes: b => `${b} B`,
    };
  }

  vm.runInContext(source('app.js') + '\n;globalThis.__app = { PRESETS, st, selectTier };', ctx, { filename: 'app.js' });
  if (loadStudio) {
    vm.runInContext(source('studio.js'), ctx, { filename: 'studio.js' });
  }

  return {
    ctx: Object.assign(ctx, ctx.__app),
    document,
    warmed,
    flushTimers() {
      const pending = [...timers.entries()];
      timers.clear();
      for (const [, { fn }] of pending) fn();
    },
    dispatchWindow(type) {
      const s = winListeners.get(type);
      if (s) for (const fn of [...s]) fn({ type });
    },
  };
}

// 1. First-time visitor falls back to PRESETS[0][1], default sliders, and manifest_v1.default_model
{
  const storage = createMemoryStorage();
  const env = createStudioEnv({ storage });
  for (let i = 0; i < 5; i++) await flush();

  const ta = env.document.querySelector('#text');
  assert.equal(ta.value, env.ctx.PRESETS[0][1], 'First visit should load PRESETS[0][1]');
  assert.equal(env.ctx.st.tier, tiersDoc.manifest_v1.default_model, 'First visit should use manifest_v1.default_model');
  assert.equal(env.document.querySelector('#r_speed').value, '1');
  assert.equal(env.document.querySelector('#r_pause').value, '1');
  assert.equal(env.document.querySelector('#r_expression').value, '1');
  assert.equal(env.document.querySelector('#r_energy').value, '1');
  assert.equal(env.document.querySelector('#clearNotice').hidden, true);
}

// 2. Draft save (debounced text, tier, sliders, pagehide) and reload restore
{
  const storage = createMemoryStorage();
  const env1 = createStudioEnv({ storage });
  for (let i = 0; i < 5; i++) await flush();

  // Select sakhiya-2 (which supports pitch)
  env1.ctx.selectTier('sakhiya-2');
  // Adjust sliders
  const speed = env1.document.querySelector('#r_speed');
  speed.value = '1.35';
  speed.dispatchEvent({ type: 'input' });
  const pitch = env1.document.querySelector('#r_pitch');
  pitch.value = '0.25';
  pitch.dispatchEvent({ type: 'input' });
  // Type custom draft (debounced) and flush via pagehide
  const ta1 = env1.document.querySelector('#text');
  ta1.value = 'मेरो आफ्नै मस्यौदा पाठ।';
  ta1.dispatchEvent({ type: 'input' });
  env1.dispatchWindow('pagehide');

  const raw = JSON.parse(storage.getItem(DRAFT_KEY));
  assert.equal(raw.text, 'मेरो आफ्नै मस्यौदा पाठ।');
  assert.equal(raw.tier, 'sakhiya-2');
  assert.equal(raw.sliders.speed, 1.35);
  assert.equal(raw.sliders.pitch, 0.25);

  // Reload into fresh VM context with same localStorage
  const env2 = createStudioEnv({ storage });
  for (let i = 0; i < 5; i++) await flush();

  assert.equal(env2.document.querySelector('#text').value, 'मेरो आफ्नै मस्यौदा पाठ।');
  assert.equal(env2.ctx.st.tier, 'sakhiya-2');
  assert.equal(env2.document.querySelector('#r_speed').value, '1.35');
  assert.equal(env2.document.querySelector('#v_speed').textContent, '1.35×');
  assert.equal(env2.document.querySelector('#r_pitch').value, '0.25');
  assert.equal(env2.document.querySelector('#r_pitch').disabled, false);
  assert.equal(env2.document.querySelector('#v_pitch').textContent, '0.25');
}

// 3. Intentionally cleared empty draft survives reload without re-inserting PRESETS[0][1]
{
  const storage = createMemoryStorage();
  const env1 = createStudioEnv({ storage });
  for (let i = 0; i < 5; i++) await flush();

  env1.document.querySelector('#clearText').click();
  assert.equal(env1.document.querySelector('#text').value, '');

  const env2 = createStudioEnv({ storage });
  for (let i = 0; i < 5; i++) await flush();

  assert.equal(env2.document.querySelector('#text').value, '', 'Intentionally cleared empty draft must stay empty after reload');
  assert.equal(env2.document.querySelector('#count').textContent, 0);
}

// 4. Unknown tier fallback + out-of-range slider clamping + language notice sync on reload
{
  const storage = createMemoryStorage({
    [DRAFT_KEY]: JSON.stringify({
      text: 'नमस्ते नेपाल।',
      tier: 'unknown-deleted-tier',
      sliders: { speed: 9.9, pause: -2, expression: 0.1, pitch: 5, energy: 'not-a-number' },
    }),
  });
  const env = createStudioEnv({ storage });
  for (let i = 0; i < 5; i++) await flush();

  assert.equal(env.ctx.st.tier, tiersDoc.manifest_v1.default_model, 'Unknown tier must fall back to default_model');
  assert.equal(env.document.querySelector('#text').value, 'नमस्ते नेपाल।');
  assert.equal(env.document.querySelector('#r_speed').value, '1.5', 'Speed must clamp to max 1.5');
  assert.equal(env.document.querySelector('#r_pause').value, '0.3', 'Pause must clamp to min 0.3');
  assert.equal(env.document.querySelector('#r_expression').value, '0.5', 'Expression must clamp to min 0.5');
  assert.equal(env.document.querySelector('#r_pitch').value, '0.6', 'Pitch must clamp to max 0.6');
  assert.equal(env.document.querySelector('#r_energy').value, '1', 'Invalid slider value must keep default');

  // Saved English tier with Nepali draft must preserve draft and show langNotice on reload
  const storageEn = createMemoryStorage({
    [DRAFT_KEY]: JSON.stringify({
      text: 'नमस्ते नेपाल।',
      tier: 'sakhiya-laya-en',
      sliders: { speed: 1.1 },
    }),
  });
  const envEn = createStudioEnv({ storage: storageEn });
  for (let i = 0; i < 5; i++) await flush();

  assert.equal(envEn.ctx.st.tier, 'sakhiya-laya-en');
  assert.equal(envEn.document.querySelector('#text').value, 'नमस्ते नेपाल।');
  assert.equal(envEn.document.querySelector('#text').lang, 'en');
  assert.equal(envEn.document.querySelector('#langNotice').hidden, false, 'Language notice must show on reload for Nepali text with EN voice');
}

// 5. Unavailable / throwing localStorage falls back cleanly without errors
{
  const brokenStorage = {
    getItem() { throw new Error('SecurityError'); },
    setItem() { throw new Error('QuotaExceededError'); },
  };
  const env = createStudioEnv({ storage: brokenStorage });
  for (let i = 0; i < 5; i++) await flush();

  assert.equal(env.document.querySelector('#text').value, env.ctx.PRESETS[0][1]);
  assert.equal(env.ctx.st.tier, tiersDoc.manifest_v1.default_model);
  env.ctx.selectTier('sakhiya-laya-en');
  const ta = env.document.querySelector('#text');
  ta.value = 'Custom text when storage fails';
  ta.dispatchEvent({ type: 'input' });
  env.flushTimers();
  env.document.querySelector('#clearText').click();
  env.document.querySelector('#undoClear').click();
  env.dispatchWindow('pagehide');
  assert.equal(ta.value, 'Custom text when storage fails');
}

// 6. #clearText uses execCommand('insertText', false, '') when supported, falls back otherwise,
//    shows Undo banner, restores on Undo click, and hides on new typing
{
  const calls = [];
  const storage = createMemoryStorage();
  const env = createStudioEnv({
    storage,
    execCommand(cmd, ui, val) {
      calls.push([cmd, ui, val]);
      const ta = env.document.querySelector('#text');
      ta.value = val;
      ta.dispatchEvent({ type: 'input' });
      return true;
    },
  });
  for (let i = 0; i < 5; i++) await flush();

  const ta = env.document.querySelector('#text');
  const clearNotice = env.document.querySelector('#clearNotice');
  ta.value = 'Important draft to protect';
  ta.dispatchEvent({ type: 'input' });
  env.flushTimers();

  env.document.querySelector('#clearText').click();
  assert.equal(ta.value, '');
  assert.equal(ta.focused, true);
  assert.equal(ta.selected, true);
  assert.deepEqual(calls[0], ['insertText', false, '']);
  assert.equal(clearNotice.hidden, false, 'Undo banner must appear after clearing non-empty text');
  assert.equal(JSON.parse(storage.getItem(DRAFT_KEY)).text, '');

  // Undo restores snapshot and hides banner
  env.document.querySelector('#undoClear').click();
  assert.equal(ta.value, 'Important draft to protect');
  assert.equal(clearNotice.hidden, true, 'Undo banner must hide after Undo');
  assert.equal(JSON.parse(storage.getItem(DRAFT_KEY)).text, 'Important draft to protect');

  // Clear again, then type new text -> hides banner
  env.document.querySelector('#clearText').click();
  assert.equal(clearNotice.hidden, false);
  ta.value = 'Fresh draft';
  ta.dispatchEvent({ type: 'input' });
  assert.equal(clearNotice.hidden, true, 'Undo banner must hide on new typing');

  // Clear when already empty -> banner stays hidden
  ta.value = '';
  ta.dispatchEvent({ type: 'input' });
  env.document.querySelector('#clearText').click();
  assert.equal(clearNotice.hidden, true, 'Clearing empty editor must not show Undo banner');

  // Fallback when execCommand returns false
  const envFallback = createStudioEnv({
    storage: createMemoryStorage(),
    execCommand() { return false; },
  });
  for (let i = 0; i < 5; i++) await flush();
  const taFb = envFallback.document.querySelector('#text');
  taFb.value = 'Fallback clear test';
  envFallback.document.querySelector('#clearText').click();
  assert.equal(taFb.value, '', 'Fallback must clear ta.value when execCommand returns false');
  assert.equal(envFallback.document.querySelector('#clearNotice').hidden, false);
  envFallback.document.querySelector('#undoClear').click();
  assert.equal(taFb.value, 'Fallback clear test');
}

// 7. Voice language switching preserves custom drafts and swaps only untouched starter presets
{
  const storage = createMemoryStorage();
  const env = createStudioEnv({ storage });
  for (let i = 0; i < 5; i++) await flush();

  const ta = env.document.querySelector('#text');
  const enSample = env.ctx.PRESETS.find(p => p[2] === 'en')[1];
  // Starting with untouched Nepali preset -> switching to EN swaps to EN preset
  env.ctx.selectTier('sakhiya-laya-en');
  assert.equal(ta.value, enSample);
  // Switching back to Nepali swaps back to Nepali preset
  env.ctx.selectTier('sakhiya-laya');
  assert.equal(ta.value, env.ctx.PRESETS[0][1]);
  // Typing custom draft -> switching to EN preserves custom draft
  ta.value = 'कस्टम नेपाली वाक्य।';
  ta.dispatchEvent({ type: 'input' });
  env.ctx.selectTier('sakhiya-laya-en');
  assert.equal(ta.value, 'कस्टम नेपाली वाक्य।');
  assert.equal(env.document.querySelector('#langNotice').hidden, false);
}

// 8. studio.js restoreTake syncs restored text, tier, and slider values into persisted draft
{
  const storage = createMemoryStorage();
  const take = {
    id: 'take-1',
    text: 'Restored take text for reload',
    modelId: 'sakhiya-2',
    modelLabel: 'Sakhiya 2',
    lang: 'ne',
    settings: { speed: 1.25, pause: 1.6, expression: 1.4, pitch: -0.2, energy: 1.15 },
    duration: 2.5,
    bytes: 4096,
    createdAt: Date.now(),
  };
  const env1 = createStudioEnv({ storage, loadStudio: true, historyItems: [take] });
  for (let i = 0; i < 10; i++) await flush();

  const historyList = env1.document.querySelector('#historyList');
  assert.equal(historyList.children.length, 1, 'Expected 1 rendered history card');
  const restoreBtn = historyList.children[0]._find(n => n.dataset && n.dataset.action === 'restore');
  assert.ok(restoreBtn, 'Expected Restore button on history card');
  restoreBtn.click();

  const persisted = JSON.parse(storage.getItem(DRAFT_KEY));
  assert.equal(persisted.text, 'Restored take text for reload');
  assert.equal(persisted.tier, 'sakhiya-2');
  assert.equal(persisted.sliders.speed, 1.25);
  assert.equal(persisted.sliders.pause, 1.6);
  assert.equal(persisted.sliders.expression, 1.4);
  assert.equal(persisted.sliders.pitch, -0.2);
  assert.equal(persisted.sliders.energy, 1.15);

  // Reload and verify restored take persists
  const env2 = createStudioEnv({ storage });
  for (let i = 0; i < 5; i++) await flush();
  assert.equal(env2.document.querySelector('#text').value, 'Restored take text for reload');
  assert.equal(env2.ctx.st.tier, 'sakhiya-2');
  assert.equal(env2.document.querySelector('#r_speed').value, '1.25');
  assert.equal(env2.document.querySelector('#r_pitch').value, '-0.2');
}

console.log('PASS: studio draft persistence, clear-text undo recovery, and history restore sync tests succeeded.');
