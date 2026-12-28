// Unit and regression tests for Studio local text/Markdown file import, drag-and-drop,
// UTF-8 BOM/CRLF normalization, undo recovery, binary/oversized rejection, and studio.js integration.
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
    this.clicked = 0;
    this.files = [];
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
    const event = Object.assign({
      target: this,
      currentTarget: this,
      defaultPrevented: false,
      preventDefault() { this.defaultPrevented = true; },
    }, ev);
    let cur = this;
    while (cur) {
      event.currentTarget = cur;
      const handler = cur['on' + event.type];
      if (typeof handler === 'function') handler(event);
      const s = cur.listeners.get(event.type);
      if (s) {
        for (const fn of [...s]) fn(event);
      }
      if (!event.bubbles) break;
      cur = cur.parentNode;
    }
    return !event.defaultPrevented;
  }
  click() {
    this.clicked++;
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
    if (sel === '.onnx-toggle' || sel === '.onnx-files') return null;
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

function makeFakeFile(name, content, { type = 'text/plain', size, mode = 'buffer' } = {}) {
  const bytes = content instanceof Uint8Array
    ? content
    : new TextEncoder().encode(String(content));
  const file = {
    name,
    type,
    size: typeof size === 'number' ? size : bytes.byteLength,
  };
  if (mode === 'buffer') {
    file.arrayBuffer = async () => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
    file.text = async () => new TextDecoder('utf-8').decode(bytes);
  } else if (mode === 'text-only') {
    file.text = async () => new TextDecoder('utf-8').decode(bytes);
  }
  return file;
}

function createStudioEnv({ storage = createMemoryStorage(), loadStudio = false, activePlayback = null } = {}) {
  const root = new FakeElement('div', 'root');
  const byId = new Map();
  const reg = (tag, id, cls = '', parent = root) => {
    const node = new FakeElement(tag, id, cls);
    if (id) byId.set(id, node);
    parent.appendChild(node);
    return node;
  };

  const studioSec = reg('section', 'studio', 'on');
  const editorPane = reg('div', '', 'pane editor', studioSec);
  const titleRow = reg('div', '', 'title-row', editorPane);
  reg('button', 'importFile', 'btn xs quiet', titleRow);
  const importInput = reg('input', 'importFileInput', 'sr-only', titleRow);
  importInput.type = 'file';
  const examples = reg('details', '', 'menu examples', titleRow);
  reg('summary', '', '', examples);
  reg('div', 'presets', 'pop', examples);
  reg('button', 'clearText', 'icon-btn xs', titleRow);
  reg('textarea', 'text', '', editorPane);
  const clearNotice = reg('div', 'clearNotice', 'clear-notice', editorPane);
  clearNotice.hidden = true;
  const clearNoticeText = reg('p', 'clearNoticeText', '', clearNotice);
  clearNoticeText.textContent = 'Text cleared.';
  const keepRawImport = reg('button', 'keepRawImport', 'btn xs', clearNotice);
  keepRawImport.hidden = true;
  reg('button', 'undoClear', 'btn xs tonal', clearNotice);
  const langNotice = reg('div', 'langNotice', 'lang-notice', editorPane);
  langNotice.hidden = true;
  reg('p', 'langNoticeText', '', langNotice);
  reg('button', 'switchNeVoice', 'btn xs tonal', langNotice);
  reg('button', 'tryEnExample', 'btn xs', langNotice);
  reg('p', 'msg', '', editorPane);

  const goBtn = reg('button', 'go', 'btn md filled', editorPane);
  reg('span', '', 'ms i-play_arrow', goBtn);
  reg('span', 'golbl', '', goBtn);
  const mdl = reg('span', 'mdl', '', editorPane);
  reg('i', '', '', mdl);
  const rtf = reg('span', 'rtf', '', editorPane);
  reg('i', '', '', rtf);
  reg('m3-wave', 'loadWave', '', editorPane);
  reg('span', 'count', '', editorPane);
  const player = reg('div', 'player', 'player', editorPane);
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
      if (sel === '.editor') return editorPane;
      if (sel === '#go .ms') return goBtn.querySelector('.ms');
      return root.querySelector(sel);
    },
    createElement(tag) { return new FakeElement(tag); },
    addEventListener(type, fn) {
      if (!docListeners.has(type)) docListeners.set(type, new Set());
      docListeners.get(type).add(fn);
    },
  };

  class FakeEvent {
    constructor(type) { this.type = type; }
  }

  const ctx = vm.createContext({
    console, URL, Promise, Map, Set, Math, Number, String, Array, Object, JSON, Date, Blob, performance,
    Uint8Array, TextDecoder, TextEncoder,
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
      warm() {},
      resolveModelUrls(base, id) { return [`${base}models/${id}/`]; },
      supportedExportFormats() { return { wav: true, mp3: true, opus: true }; },
      async load() {
        return {
          info: { loadMs: 5 },
          play() { return activePlayback; },
        };
      },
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
      async list() { return []; },
      makeSnippet: t => String(t || '').trim().slice(0, 60),
      makeFilename: id => `sakhiya-${id}.wav`,
      formatBytes: b => `${b} B`,
    };
  }

  vm.runInContext(source('app.js') + '\n;globalThis.__app = { PRESETS, st, selectTier, stripMarkdownForSpeech, normalizeImportedText, validateImportFile, readImportFileText };', ctx, { filename: 'app.js' });
  if (loadStudio) {
    vm.runInContext(source('studio.js'), ctx, { filename: 'studio.js' });
  }

  return {
    ctx: Object.assign(ctx, ctx.__app),
    document,
    editorPane,
    storage,
  };
}

// 1. Markup and CSS contract checks
{
  const html = source('index.html');
  assert.match(html, /id="importFile"[^>]*class="btn xs quiet"/, 'docs/index.html must include #importFile button in toolbar');
  assert.match(html, /class="ms i-upload_file"/, 'Import button must use existing .i-upload_file icon');
  assert.match(html, /<input[^>]+type="file"[^>]+id="importFileInput"[^>]+accept="\.txt,\.md,\.markdown,text\/plain,text\/markdown"/, 'docs/index.html must include hidden file input with .txt/.md/.markdown accept filter');
  assert.match(html, /id="clearNotice"[^>]*role="status"[^>]*aria-live="polite"/, '#clearNotice must preserve role="status" aria-live="polite"');
  assert.match(html, /id="keepRawImport"[^>]*type="button"[^>]*hidden>Keep raw<\/button>/, 'docs/index.html must include hidden #keepRawImport button in #clearNotice');
  assert.match(html, /id="msg"[^>]*role="status"[^>]*aria-live="polite"/, '#msg must announce status and errors with role="status" aria-live="polite"');

  const css = source('styles/workspace.css');
  assert.match(css, /\.editor\.is-dragover\s+#text/, 'workspace.css must style the dragover drop highlight');
}

// 2. Toolbar Import button opens hidden file input and imports UTF-8 .txt with BOM + CRLF normalization
{
  const env = createStudioEnv();
  for (let i = 0; i < 5; i++) await flush();

  const ta = env.document.querySelector('#text');
  const importBtn = env.document.querySelector('#importFile');
  const importInput = env.document.querySelector('#importFileInput');
  const clearNotice = env.document.querySelector('#clearNotice');
  const clearNoticeText = env.document.querySelector('#clearNoticeText');
  const undoBtn = env.document.querySelector('#undoClear');

  const originalDraft = 'मेरो पुरानो ड्राफ्ट।';
  ta.value = originalDraft;
  ta.dispatchEvent({ type: 'input' });

  importBtn.click();
  assert.equal(importInput.clicked, 1, 'Clicking #importFile must open the hidden #importFileInput picker');

  const fileContent = '\uFEFFनमस्ते नेपाल!\r\nदोस्रो हरफ।\rतेस्रो हरफ।';
  importInput.value = 'C:\\fakepath\\script.txt';
  importInput.files = [makeFakeFile('script.txt', fileContent)];
  importInput.dispatchEvent({ type: 'change' });
  for (let i = 0; i < 5; i++) await flush();

  const expected = 'नमस्ते नेपाल!\nदोस्रो हरफ।\nतेस्रो हरफ।';
  assert.equal(ta.value, expected, 'Imported text must strip UTF-8 BOM and normalize CRLF/CR to LF');
  assert.equal(ta.focused, true, 'Editor textarea must retain keyboard focus after import');
  assert.equal(env.document.querySelector('#count').textContent, expected.length, '#count must reflect imported text length');
  assert.equal(importInput.value, '', 'File input value must be reset after import so same file can be re-imported');
  assert.equal(clearNotice.hidden, false, 'Import banner must be visible');
  assert.equal(clearNoticeText.textContent, 'Imported script.txt.', 'Import banner must display imported filename');
  assert.equal(undoBtn.hidden, false, 'Undo button must be shown when overwriting non-empty draft');
  assert.equal(JSON.parse(env.storage.getItem(DRAFT_KEY)).text, expected, 'Imported text must flush to localStorage');

  // Re-importing the same filename after external edit must work cleanly
  importInput.value = 'C:\\fakepath\\script.txt';
  importInput.files = [makeFakeFile('script.txt', 'Updated script content')];
  importInput.dispatchEvent({ type: 'change' });
  for (let i = 0; i < 5; i++) await flush();
  assert.equal(ta.value, 'Updated script content', 'Re-importing the same filename must load updated content');
  assert.equal(importInput.value, '', 'File input value must be reset again');

  // Clicking Undo restores the immediately prior text and updates localStorage
  undoBtn.click();
  assert.equal(ta.value, expected, 'Undo must restore prior editor text');
  assert.equal(clearNotice.hidden, true, 'Undo must hide banner');
  assert.equal(JSON.parse(env.storage.getItem(DRAFT_KEY)).text, expected, 'Undo must persist restored draft to localStorage');

  // Clearing text after an import must restore the default "Text cleared." banner text
  env.document.querySelector('#clearText').click();
  assert.equal(ta.value, '');
  assert.equal(clearNotice.hidden, false);
  assert.equal(clearNoticeText.textContent, 'Text cleared.', 'Clearing text must reset banner text back to Text cleared.');
}

// 3. Drag-and-drop highlight state (with nested child transitions) and .md file drop + language notice update
{
  const env = createStudioEnv();
  for (let i = 0; i < 5; i++) await flush();

  env.ctx.selectTier('sakhiya-laya-en');
  const ta = env.document.querySelector('#text');
  const editorPane = env.editorPane;
  const langNotice = env.document.querySelector('#langNotice');
  const fileDropTransfer = { types: ['Files'], files: [], dropEffect: '' };

  // Enter editor pane, then enter child textarea, then leave parent -> still highlighted
  editorPane.dispatchEvent({ type: 'dragenter', dataTransfer: fileDropTransfer });
  assert.equal(editorPane.classList.contains('is-dragover'), true);
  assert.equal(ta.classList.contains('is-dragover'), true);

  ta.dispatchEvent({ type: 'dragenter', bubbles: true, dataTransfer: fileDropTransfer });
  editorPane.dispatchEvent({ type: 'dragleave', dataTransfer: fileDropTransfer });
  assert.equal(editorPane.classList.contains('is-dragover'), true, 'Nested child drag transition must not clear drop highlight');

  // Leaving outer pane clears highlight
  editorPane.dispatchEvent({ type: 'dragleave', dataTransfer: fileDropTransfer });
  assert.equal(editorPane.classList.contains('is-dragover'), false, 'dragleave outside editor must clear drop highlight');

  // Dragover sets copy dropEffect and highlight; drop imports Markdown file and clears highlight
  editorPane.dispatchEvent({ type: 'dragover', dataTransfer: fileDropTransfer });
  assert.equal(fileDropTransfer.dropEffect, 'copy');
  assert.equal(editorPane.classList.contains('is-dragover'), true);

  const mdFile = makeFakeFile('notes.md', '# नमस्ते\nयो नेपाली मार्कडाउन हो।', { type: 'text/markdown' });
  editorPane.dispatchEvent({
    type: 'drop',
    dataTransfer: { types: ['Files'], files: [mdFile] },
  });
  for (let i = 0; i < 5; i++) await flush();

  assert.equal(editorPane.classList.contains('is-dragover'), false, 'Drop must clear highlight');
  assert.equal(ta.value, 'नमस्ते\nयो नेपाली मार्कडाउन हो।', 'Dropping .md file must strip Markdown heading syntax');
  assert.equal(env.document.querySelector('#clearNoticeText').textContent, 'Imported notes.md (Markdown syntax cleaned).');
  assert.equal(env.document.querySelector('#keepRawImport').hidden, false, 'Keep raw button must be visible after Markdown cleaning');
  assert.equal(langNotice.hidden, false, 'Importing Nepali Markdown with English voice must show language mismatch notice');
}

// 4. Reject unsupported extensions, binary null-byte payloads, invalid UTF-8 bytes, empty files, and >1 MB files
{
  const env = createStudioEnv();
  for (let i = 0; i < 5; i++) await flush();

  const ta = env.document.querySelector('#text');
  const msg = env.document.querySelector('#msg');
  const importInput = env.document.querySelector('#importFileInput');
  const kept = 'Keep this existing draft untouched.';
  ta.value = kept;
  ta.dispatchEvent({ type: 'input' });

  const badCases = [
    { label: 'PDF file', file: makeFakeFile('document.pdf', '%PDF-1.7\nhello', { type: 'application/pdf' }) },
    { label: 'PNG image', file: makeFakeFile('photo.png', new Uint8Array([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]), { type: 'image/png' }) },
    { label: 'null byte in .txt', file: makeFakeFile('binary.txt', new Uint8Array([0x48, 0x69, 0x00, 0x21])) },
    { label: 'null byte via text-only fallback', file: makeFakeFile('binary2.txt', 'hello\0world', { mode: 'text-only' }) },
    { label: 'invalid UTF-8 binary bytes in .txt', file: makeFakeFile('corrupt.txt', new Uint8Array([0xFF, 0xFE, 0x80, 0x81])) },
    { label: 'empty 0-byte file', file: makeFakeFile('empty.txt', '') },
    { label: 'whitespace-only file', file: makeFakeFile('blank.md', '   \r\n\t  ') },
    { label: 'oversized >1 MB file', file: makeFakeFile('huge.txt', 'a'.repeat(1024), { size: 1024 * 1024 + 1 }) },
  ];

  for (const tc of badCases) {
    msg.textContent = '';
    importInput.value = 'C:\\fakepath\\' + tc.file.name;
    importInput.files = [tc.file];
    importInput.dispatchEvent({ type: 'change' });
    for (let i = 0; i < 5; i++) await flush();

    assert.equal(ta.value, kept, `${tc.label}: #text must remain unchanged`);
    assert.ok(msg.textContent.length > 0, `${tc.label}: #msg must display an actionable error message`);
    assert.equal(importInput.value, '', `${tc.label}: file input value must still be reset`);
  }
}

// 5. Importing a file cancels active background synthesis via studio.js #text input listener
{
  let cancelCalls = 0;
  const listeners = new Map();
  const fakePb = {
    playing: false,
    synthesizing: true,
    bufferingComplete: false,
    duration: 1.5,
    on(type, fn) { listeners.set(type, fn); },
    stop() { this.playing = false; },
    cancel() { cancelCalls++; this.playing = false; this.synthesizing = false; },
  };
  const env = createStudioEnv({ loadStudio: true, activePlayback: fakePb });
  for (let i = 0; i < 10; i++) await flush();

  // Start a take in studio.js so activePb is set and still buffering
  env.document.querySelector('#go').click();
  for (let i = 0; i < 10; i++) await flush();

  // Drop a new .txt file onto the editor -> replaceText dispatches input -> studio.js cancels background synth
  env.editorPane.dispatchEvent({
    type: 'drop',
    dataTransfer: {
      types: ['Files'],
      files: [makeFakeFile('chapter1.txt', 'Fresh chapter narration text.')],
    },
  });
  for (let i = 0; i < 5; i++) await flush();

  assert.equal(env.document.querySelector('#text').value, 'Fresh chapter narration text.');
  assert.ok(cancelCalls >= 1, 'Importing a file must trigger background synthesis cancellation in studio.js');
}

// 6. Unit tests for stripMarkdownForSpeech and normalizeImportedText (.md/.markdown vs .txt)
{
  const env = createStudioEnv();
  const { stripMarkdownForSpeech, normalizeImportedText } = env.ctx;

  const nepaliMd = [
    '---',
    'title: सखिया परिचय',
    'author: निकित',
    '---',
    '',
    '# **सखिया** परिचय ##',
    '',
    '> यो _नेपाली_ र **अंग्रेजी** [ब्राउजर टीटीएस](https://nikithamal.github.io/Sakhiya/) हो।',
    '',
    '![सखिया लोगो](https://example.com/logo.png "Logo") ![](https://example.com/empty.png)',
    '',
    '- पहिलो बुँदा `कोड` सहित।',
    '- [x] दोस्रो ~~पुरानो~~ बुँदा।',
    '1. तेस्रो [सन्दर्भ][ref1] बुँदा।',
    '',
    '---',
    '',
    '```js',
    'const url = "https://example.com/api";',
    'console.log(1 + 2 === 3);',
    '```',
    '',
    'अन्तिम हरफ <break time="1.0s" /> समाप्त।',
    '',
    '[ref1]: https://example.com/reference "Ref Title"',
  ].join('\n');

  const cleanedNe = normalizeImportedText(nepaliMd, 'article.MD');
  assert.ok(!cleanedNe.includes('title:'), 'YAML frontmatter must be stripped');
  assert.ok(!cleanedNe.includes('https://'), 'Markdown link/image/reference URLs must be stripped');
  assert.ok(!cleanedNe.includes('console.log'), 'Fenced code block body must be omitted');
  assert.ok(!cleanedNe.includes('```'), 'Code fence delimiters must be omitted');
  assert.ok(!cleanedNe.includes('# '), 'ATX heading markers must be stripped');
  assert.ok(!cleanedNe.includes('**') && !cleanedNe.includes('~~'), 'Emphasis and strikethrough markers must be stripped');
  assert.ok(!cleanedNe.includes('[ref1]:'), 'Reference link definitions must be removed');
  assert.ok(cleanedNe.includes('सखिया परिचय'), 'Nepali heading text must be preserved');
  assert.ok(cleanedNe.includes('यो नेपाली र अंग्रेजी ब्राउजर टीटीएस हो।'), 'Devanagari prose, matras, and danda must be preserved');
  assert.ok(cleanedNe.includes('सखिया लोगो'), 'Non-empty image alt text must be preserved');
  assert.ok(cleanedNe.includes('पहिलो बुँदा कोड सहित।'), 'Inline code text must be preserved without backticks');
  assert.ok(cleanedNe.includes('दोस्रो पुरानो बुँदा।'), 'Task list checkbox and strikethrough markers must be stripped');
  assert.ok(cleanedNe.includes('तेस्रो सन्दर्भ बुँदा।'), 'Ordered list marker and reference link must resolve to label');
  assert.ok(cleanedNe.includes('अन्तिम हरफ <break time="1.0s" /> समाप्त।'), 'Explicit <break> tags must be preserved');
  assert.ok(cleanedNe.includes('\n\n'), 'Blank-line paragraph boundaries must be preserved');

  const englishMd = [
    '---',
    'title: Release Notes',
    '---',
    '## Welcome to [Sakhiya](https://en.wikipedia.org/wiki/Nepal_(country))',
    '',
    'Read <https://sakhiya.org/docs> and use `snake_case_name` with **bold and *italic* text**.',
    '',
    '~~~python',
    'def speak(x):',
    '    return x + 1',
    '~~~',
    '',
    'After pause <break time="0.5s" /> continue speaking.',
  ].join('\n');

  const cleanedEn = normalizeImportedText(englishMd, 'README.markdown');
  assert.ok(!cleanedEn.includes('Release Notes'), 'English YAML frontmatter must be stripped');
  assert.ok(!cleanedEn.includes('https://'), 'English URLs and autolinks must be stripped');
  assert.ok(!cleanedEn.includes('def speak'), 'Tilde-fenced code blocks must be omitted');
  assert.ok(cleanedEn.includes('Welcome to Sakhiya'), 'Links with balanced parentheses must resolve to label');
  assert.ok(cleanedEn.includes('snake_case_name'), 'Underscores inside identifiers must not be mangled');
  assert.ok(cleanedEn.includes('bold and italic text'), 'Nested emphasis markers must be stripped');
  assert.ok(cleanedEn.includes('After pause <break time="0.5s" /> continue speaking.'), 'English <break> tag must be preserved');

  // .txt pass-through must NOT invoke stripMarkdownForSpeech
  const rawTxt = '\uFEFF---\r\ntitle: Keep\r\n---\r\n# Heading *bold* https://example.com\r\n';
  const normalizedTxt = normalizeImportedText(rawTxt, 'notes.txt');
  assert.equal(normalizedTxt, '---\ntitle: Keep\n---\n# Heading *bold* https://example.com\n', '.txt files must only strip BOM and normalize CRLF');
  assert.equal(stripMarkdownForSpeech('**अ** *ब*'), 'अ ब', 'Single-character Devanagari emphasis must strip cleanly');
}

// 7. Downstream pipeline verification: stripped Nepali & English Markdown produce zero spoken URLs/frontmatter/fences
{
  const env = createStudioEnv();
  const { normalizeImportedText } = env.ctx;

  const frontBox = {
    console, TextDecoder, TextEncoder, URL, performance, setTimeout, clearTimeout,
    fetch: async u => ({ ok: true, json: async () => JSON.parse(source(String(u))), text: async () => source(String(u)) }),
  };
  frontBox.window = frontBox.self = frontBox;
  vm.createContext(frontBox);
  for (const f of ['g2p.js', 'voca_frontend.js', 'prosody.js', 'sakhiya.js']) {
    vm.runInContext(source(f), frontBox, { filename: f });
  }
  await frontBox.SK.load('data/frontend.json');

  const neSample = '---\ntitle: test\n---\n# समाचार\n\nयो [सखिया](https://nikithamal.github.io/Sakhiya/) समाचार हो।\n\n```js\nconst a = 1 + 2;\n```\n\nअर्को वाक्य <break time="1.0s" /> धन्यवाद।';
  const enSample = '---\nauthor: demo\n---\n# Update\n\nVisit [our docs](https://sakhiya.org/docs/index.html) today.\n\n~~~\nlet x = a + b;\n~~~\n\nReady to speak <break time="0.5s" /> now.';

  const neClean = normalizeImportedText(neSample, 'news.md');
  const neChunks = frontBox.Sakhiya.chunkText(neClean);
  const neSpoken = neChunks.map(c => frontBox.SK.spellSigns(c.text, true)).join(' ');
  assert.ok(!/कोलन|स्ल्याश|http|title|const|प्लस|```/i.test(neSpoken), `Nepali spoken output must not contain URLs/frontmatter/code: ${neSpoken}`);
  assert.ok(neChunks.some(c => c.breakAfter === 1), 'Nepali <break time="1.0s" /> must survive chunkText');

  const enClean = normalizeImportedText(enSample, 'update.markdown');
  const enChunks = frontBox.Sakhiya.chunkText(enClean);
  const enSpoken = enChunks.map(c => frontBox.SK.normalizeEn(frontBox.SK.spellSigns(c.text, false))).join(' ');
  assert.ok(!/colon|slash|http|author|let x|plus|~~~/i.test(enSpoken), `English spoken output must not contain URLs/frontmatter/code: ${enSpoken}`);
  assert.ok(enChunks.some(c => c.breakAfter === 0.5), 'English <break time="0.5s" /> must survive chunkText');
}

// 8. Keep raw toggle, #count accuracy, Undo recovery, manual-edit clearing, .txt pass-through, and empty-after-strip recovery
{
  const env = createStudioEnv();
  for (let i = 0; i < 5; i++) await flush();

  const ta = env.document.querySelector('#text');
  const countEl = env.document.querySelector('#count');
  const importInput = env.document.querySelector('#importFileInput');
  const clearNotice = env.document.querySelector('#clearNotice');
  const clearNoticeText = env.document.querySelector('#clearNoticeText');
  const keepRawBtn = env.document.querySelector('#keepRawImport');
  const undoBtn = env.document.querySelector('#undoClear');
  const msg = env.document.querySelector('#msg');

  const priorDraft = 'अघिल्लो ड्राफ्ट यहाँ छ।';
  ta.value = priorDraft;
  ta.dispatchEvent({ type: 'input' });

  const rawMd = '---\ntitle: Demo\n---\n# नमस्ते\n\n[सखिया](https://example.com) <break time="1.0s" /> बोल्छ।';
  const expectedClean = 'नमस्ते\n\nसखिया <break time="1.0s" /> बोल्छ।';
  importInput.files = [makeFakeFile('demo.md', rawMd, { type: 'text/markdown' })];
  importInput.dispatchEvent({ type: 'change' });
  for (let i = 0; i < 5; i++) await flush();

  assert.equal(ta.value, expectedClean, 'Markdown import must load cleaned prose into #text');
  assert.equal(countEl.textContent, 'नमस्ते\n\nसखिया  बोल्छ।'.length, '#count must reflect cleaned spoken characters excluding <break> tags');
  assert.equal(JSON.parse(env.storage.getItem(DRAFT_KEY)).text, expectedClean, 'Cleaned Markdown must flush to localStorage');
  assert.equal(clearNotice.hidden, false);
  assert.equal(clearNoticeText.textContent, 'Imported demo.md (Markdown syntax cleaned).');
  assert.equal(keepRawBtn.hidden, false, 'Keep raw button must be shown after Markdown cleaning');
  assert.equal(undoBtn.hidden, false, 'Undo button must be shown when prior draft existed');

  // Click Keep raw -> restores unstripped UTF-8 text, updates #count and localStorage, keeps Undo available
  keepRawBtn.click();
  assert.equal(ta.value, rawMd, 'Keep raw must restore unstripped normalized Markdown text');
  assert.equal(countEl.textContent, rawMd.replace(/<break[^>]+>/gi, '').length, '#count must update to raw Markdown length');
  assert.equal(JSON.parse(env.storage.getItem(DRAFT_KEY)).text, rawMd, 'Keep raw must persist raw text to localStorage');
  assert.equal(keepRawBtn.hidden, true, 'Keep raw button must hide after switching to raw');
  assert.equal(undoBtn.hidden, false, 'Undo must remain available after Keep raw');

  // Click Undo -> restores prior draft before the import
  undoBtn.click();
  assert.equal(ta.value, priorDraft, 'Undo after Keep raw must restore the prior draft');
  assert.equal(clearNotice.hidden, true);
  assert.equal(JSON.parse(env.storage.getItem(DRAFT_KEY)).text, priorDraft);

  // Manual edit clears Keep raw state and hides banner
  importInput.files = [makeFakeFile('edit-test.md', '# Title\nBody', { type: 'text/markdown' })];
  importInput.dispatchEvent({ type: 'change' });
  for (let i = 0; i < 5; i++) await flush();
  assert.equal(keepRawBtn.hidden, false);
  ta.value = 'Title\nBody edited';
  ta.dispatchEvent({ type: 'input' });
  assert.equal(clearNotice.hidden, true, 'Manual edit must hide banner');
  assert.equal(keepRawBtn.hidden, true, 'Manual edit must hide and clear Keep raw state');
  keepRawBtn.click();
  assert.equal(ta.value, 'Title\nBody edited', 'Stale Keep raw click after manual edit must be a no-op');

  // Importing a .txt file with Markdown-like characters must NOT strip or show Keep raw
  const txtWithMd = '# Not a heading\n**bold** [link](https://example.com)';
  importInput.files = [makeFakeFile('plain.txt', txtWithMd, { type: 'text/plain' })];
  importInput.dispatchEvent({ type: 'change' });
  for (let i = 0; i < 5; i++) await flush();
  assert.equal(ta.value, txtWithMd, '.txt import must leave Markdown-like syntax untouched');
  assert.equal(keepRawBtn.hidden, true, '.txt import must not show Keep raw button');
  assert.equal(clearNoticeText.textContent, 'Imported plain.txt.');

  // Markdown file whose stripping leaves no speakable text -> reports error, preserves draft, offers Keep raw recovery
  const codeOnlyMd = '---\ntitle: Code Only\n---\n```js\nconsole.log("hi");\n```';
  msg.textContent = '';
  importInput.files = [makeFakeFile('code-only.md', codeOnlyMd, { type: 'text/markdown' })];
  importInput.dispatchEvent({ type: 'change' });
  for (let i = 0; i < 5; i++) await flush();
  assert.equal(ta.value, txtWithMd, 'Empty-after-strip Markdown must not clobber existing draft');
  assert.ok(msg.textContent.includes('No speakable text'), 'Empty-after-strip Markdown must report an error in #msg');
  assert.equal(clearNotice.hidden, false, 'Empty-after-strip Markdown must show recovery banner');
  assert.equal(keepRawBtn.hidden, false, 'Empty-after-strip Markdown must offer Keep raw recovery');
  keepRawBtn.click();
  assert.equal(ta.value, codeOnlyMd, 'Keep raw recovery must load the raw Markdown text');
  assert.equal(undoBtn.hidden, false, 'Undo must allow returning to the draft preserved before recovery');
  undoBtn.click();
  assert.equal(ta.value, txtWithMd, 'Undo after Keep raw recovery must restore the previous draft');
}

console.log('PASS: local text/Markdown file import, Markdown stripping, Keep raw toggle, drag-and-drop, undo, validation, and studio cancellation tests succeeded.');
