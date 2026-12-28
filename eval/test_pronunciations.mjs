// Unit and integration tests for Studio alias dictionary, SDK pronunciation rules,
// worker single-pass longest-match-first substitution, Unicode word boundaries, and storage fallback.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { setImmediate as flush } from 'node:timers/promises';

const source = name => readFileSync(new URL('../docs/' + name, import.meta.url), 'utf8');

function loadTtsPronunciations() {
  const ctx = vm.createContext({
    console, performance, Float32Array, Int32Array, BigInt64Array, Uint8Array, BigInt, Math, Map, Set,
    SK: {
      normalizeAsync: async t => t,
      normalizeEn: t => t.trim(),
      hasBiEnLexicon: () => true,
      vocaSymbols: () => ({ sym: ['<s>', 'k', 'a', '</s>'], stress: [0, 0, 0, 0] }),
      vocaSymbolsEn: chunk => ({ sym: ['<bos>', 'k', 'a', '<eos>'], stress: [0, 0, 0, 0], words: String(chunk).trim().split(/\s+/).filter(Boolean) }),
      vocaSymbolsBi: () => ({ sym: ['<s>', 'k', 'a', '</s>'], lang_ids: [0, 0, 0, 0] }),
      textToPhones: () => ['k', 'a'],
      textToPhonesAcc: () => ({ ph: ['k', 'a'], dm: [1, 1], off: null }),
    },
    LayaSF: {
      synthesize(_h, _n, _f0, T) { return new Float32Array(T * 256).fill(0.2); },
    },
    ort: {
      Tensor: class {
        constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; }
      },
    },
  });
  ctx.window = ctx;
  ctx.self = ctx;
  vm.runInContext(source('prosody.js'), ctx, { filename: 'prosody.js' });
  vm.runInContext(source('tts.js'), ctx, { filename: 'tts.js' });
  return { P: ctx.SakhiyaPronunciations, SakhiyaWeb: ctx.SakhiyaWeb };
}

function loadDictionaryModule() {
  const ctx = vm.createContext({
    console, Date, Math, Number, String, Array, Object, Map, Set, JSON, SyntaxError,
  });
  ctx.window = ctx;
  ctx.globalThis = ctx;
  vm.runInContext(source('dictionary.js'), ctx, { filename: 'dictionary.js' });
  return ctx.SakhiyaDictionary;
}

const { P, SakhiyaWeb } = loadTtsPronunciations();
const D = loadDictionaryModule();

// 1. Single-pass longest-match-first, circular rules, chained rules, and regex metacharacters
{
  const longest = P.apply('OpenAI GPT-4 and OpenAI', [
    { from: 'OpenAI', to: 'ओपन एआई' },
    { from: 'OpenAI GPT-4', to: 'ओपन एआई जीपीटी फोर' },
  ], 'ne');
  assert.equal(longest, 'ओपन एआई जीपीटी फोर and ओपन एआई');

  // Circular rules A -> B and B -> A must terminate in a single non-recursive pass
  const circular = P.apply('alpha beta alpha', [
    { from: 'alpha', to: 'beta' },
    { from: 'beta', to: 'alpha' },
  ], 'all');
  assert.equal(circular, 'beta alpha beta');

  // Chained rules A -> B and B -> C must not recursively rewrite A to C
  const chained = P.apply('foo bar', [
    { from: 'foo', to: 'bar' },
    { from: 'bar', to: 'baz' },
  ], 'all');
  assert.equal(chained, 'bar baz');

  // Regex metacharacters in source text must be matched literally without throwing
  const meta = P.apply('Use C++ and $100 (USD) [now].', [
    { from: 'C++', to: 'see plus plus' },
    { from: '$100', to: 'one hundred dollars' },
    { from: '(USD)', to: 'US dollars', wholeWord: false },
  ], 'en');
  assert.equal(meta, 'Use see plus plus and one hundred dollars US dollars [now].');
}

// 2. Unicode word-boundary matching for Devanagari (including vowel signs & halant) and Latin
{
  // Devanagari: whole-word "राम" must NOT corrupt "राम्रो" (halant) or "रामायण" (matra) or "श्रीराम"
  const deva = P.apply('राम आयो। राम। राम्रो रामायण श्रीराम', [
    { from: 'राम', to: 'राम्', wholeWord: true },
  ], 'ne');
  assert.equal(deva, 'राम् आयो। राम्। राम्रो रामायण श्रीराम');

  // Devanagari with matra & chandrabindu
  const devaMatra = P.apply('काठमाडौँ र काठमाडौँको मौसम।', [
    { from: 'काठमाडौँ', to: 'काठमान्डु', wholeWord: true },
  ], 'ne');
  assert.equal(devaMatra, 'काठमान्डु र काठमाडौँको मौसम।');

  // Latin whole-word: "AI" must NOT corrupt "OpenAI" or "AIR", but must match "(AI)" and "AI."
  const latin = P.apply('AI helps OpenAI and AIR (AI).', [
    { from: 'AI', to: 'एआई', wholeWord: true, caseSensitive: true },
  ], 'ne');
  assert.equal(latin, 'एआई helps OpenAI and AIR (एआई).');

  // Case sensitivity toggle
  const caseInsensitive = P.apply('qr and QR', [
    { from: 'QR', to: 'क्यूआर', caseSensitive: false },
  ], 'ne');
  assert.equal(caseInsensitive, 'क्यूआर and क्यूआर');

  const caseSensitive = P.apply('qr and QR', [
    { from: 'QR', to: 'क्यूआर', caseSensitive: true },
  ], 'ne');
  assert.equal(caseSensitive, 'qr and क्यूआर');

  // Substring mode (wholeWord: false)
  const sub = P.apply('OpenAI', [
    { from: 'AI', to: 'एआई', wholeWord: false },
  ], 'ne');
  assert.equal(sub, 'Openएआई');
}

// 3. Language scope filtering (all, ne, en, ne-en) and invalid/empty rule safety
{
  const rules = [
    { from: 'QR', to: 'क्यूआर', lang: 'ne' },
    { from: 'QR', to: 'cue are', lang: 'en' },
    { from: 'QR', to: 'क्यू आर', lang: 'ne-en' },
    { from: 'Sakhiya', to: 'सखिया', lang: 'all' },
    null,
    undefined,
    42,
    { from: '', to: 'x' },
    { from: '   ', to: 'x' },
    { from: 'valid', to: '' },
    { from: 'disabled', to: 'nope', enabled: false },
  ];
  assert.equal(P.apply('Sakhiya QR disabled', rules, 'ne'), 'सखिया क्यूआर disabled');
  assert.equal(P.apply('Sakhiya QR disabled', rules, 'en'), 'सखिया cue are disabled');
  assert.equal(P.apply('Sakhiya QR disabled', rules, 'ne-en'), 'सखिया क्यू आर disabled');
  assert.equal(P.apply('hello', null, 'ne'), 'hello');
  assert.equal(P.apply('hello', 'not-an-array', 'ne'), 'hello');
}

// 4. End-to-end _sayLaya across Nepali, English, and Bilingual configs preserves norm & triggers audio synthesis
{
  function makeMockLaya(cfg) {
    const engine = new SakhiyaWeb();
    engine.laya = true;
    engine.cfg = Object.assign({
      sample_rate: 24000,
      default_speed: 1.0,
      default_pitch_range: 1.0,
      laya_sf: true,
      symbols: ['_', '|', '<s>', '</s>', ',', 'k', 'a'],
      phone_ids: [5, 6],
      edge_ids: [2, 3],
      vowel_ids: [6],
    }, cfg);
    engine.bi = engine.cfg.lang === 'ne-en';
    engine.sess = {
      c_enc: {
        run: async ({ tokens }) => {
          const L = tokens.dims[1];
          return {
            hidden: { data: new Float32Array(L * 4), dims: [1, L, 4] },
            dur_log: { data: new Float32Array(L).fill(Math.log1p(2)) },
            pause_logit: { data: new Float32Array(L).fill(1) },
          };
        },
      },
      c_dec: {
        run: async () => ({
          h_coeffs: { data: new Float32Array(1) },
          n_coeffs: { data: new Float32Array(1) },
          f0_hz: { data: new Float32Array(1) },
        }),
      },
    };
    engine._trimEdges = w => w;
    return engine;
  }

  const neEngine = makeMockLaya({ lang: 'ne' });
  const neRes = await neEngine.say('OpenAI ले नयाँ मोडेल ल्यायो।', {
    lang: 'ne',
    pronunciations: [{ from: 'OpenAI', to: 'ओपन एआई', lang: 'ne' }],
  });
  assert.equal(neRes.norm, 'ओपन एआई ले नयाँ मोडेल ल्यायो।');
  assert.ok(neRes.wav.length > 0);

  const enEngine = makeMockLaya({
    lang: 'en',
    symbols: ['_', '<bos>', '<eos>', 'k', 'a'],
    phone_ids: [3, 4],
    edge_ids: [1, 2],
    vowel_ids: [4],
  });
  const enRes = await enEngine.say('Scan the QR code.', {
    lang: 'en',
    pronunciations: [{ from: 'QR', to: 'cue are', lang: 'en' }],
  });
  assert.equal(enRes.norm, 'Scan the cue are code.');
  assert.ok(enRes.wav.length > 0);

  const biEngine = makeMockLaya({ lang: 'ne-en', bilingual: true });
  const biRes = await biEngine.say('OpenAI ले QR code सुरु गर्यो।', {
    lang: 'auto',
    pronunciations: [
      { from: 'OpenAI', to: 'ओपन एआई', lang: 'all' },
      { from: 'QR', to: 'क्यूआर', lang: 'ne-en' },
    ],
  });
  assert.equal(biRes.norm, 'ओपन एआई ले क्यूआर code सुरु गर्यो।');
  assert.ok(biRes.wav.length > 0);
}

// 5. SDK + Worker integration: Sakhiya.load({ pronunciations }), Voice helpers, per-call overrides, ignored clean
{
  const postedToWorker = [];
  const workerEnv = vm.createContext({
    console, URL, Promise, Map, Set, Float32Array, Uint8Array, performance,
    postMessage(msg) {
      if (workerBridge.onmessage) queueMicrotask(() => workerBridge.onmessage({ data: msg }));
    },
    importScripts() {
      workerEnv.SK = {
        load: () => Promise.resolve(),
        expand: t => t,
        normalizeAsync: async t => t,
      };
      workerEnv.STYLES = { neutral: { pause_scale: 1, pitch_scale: 1, pitch_shift: 0, energy_scale: 1 } };
      workerEnv.MC = { registerModel() {} };
      workerEnv.SakhiyaPronunciations = P;
      workerEnv.SakhiyaWeb = class {
        constructor() { this.sess = {}; this.cfg = null; this.loadMs = 1; }
        async init() {}
        clearSpeech(wav) { return wav; }
        async say(text, opts) {
          const rewritten = P.apply(text, opts.pronunciations || [], opts.lang || 'ne');
          return { wav: Float32Array.of(0.2, 0.1, 0.2, 0.1), sr: 24000, norm: rewritten, phones: 'p' };
        }
      };
    },
    fetch() {
      return Promise.resolve({ ok: true, async json() { return { sample_rate: 24000, lang: 'ne', model_rev: 'r1' }; } });
    },
  });
  workerEnv.self = workerEnv;
  vm.runInContext(source('sakhiya-worker.js'), workerEnv, { filename: 'sakhiya-worker.js' });

  let workerBridge = null;
  class BridgedWorker {
    constructor() { workerBridge = this; }
    postMessage(msg) {
      postedToWorker.push(msg);
      workerEnv.onmessage({ data: msg });
    }
    terminate() {}
  }
  class MockAudioContext {
    currentTime = 0;
    state = 'running';
    createBuffer(_, length, rate) { return { duration: length / rate, copyToChannel() {} }; }
    createBufferSource() { return { connect() {}, start() {}, stop() {}, disconnect() {} }; }
    async close() {}
  }

  const sdkEnv = vm.createContext({
    Worker: BridgedWorker,
    URL, Blob, AudioContext: MockAudioContext, performance, console,
    document: {},
    location: new URL('https://example.org/'),
    setTimeout: queueMicrotask,
  });
  sdkEnv.window = sdkEnv;
  vm.runInContext(source('sakhiya.js'), sdkEnv, { filename: 'sakhiya.js' });

  const voice = await sdkEnv.Sakhiya.load({
    model: 'sakhiya-laya',
    pronunciations: [
      { from: 'OpenAI', to: 'ओपन एआई' },
      { from: '', to: 'ignored-empty' },
    ],
  });
  assert.equal(voice.getPronunciations().length, 1);

  // Instance default applies on speak() and does not mark pronunciations as ignored
  const r1 = await voice.speak('OpenAI समाचार।');
  assert.equal(r1.normalized, 'ओपन एआई समाचार।');
  assert.deepEqual(Array.from(r1.ignored), []);

  // Per-call override merges on top of instance defaults
  const r2 = await voice.speak('OpenAI QR समाचार।', {
    pronunciations: [
      { from: 'QR', to: 'क्यूआर' },
      { from: 'OpenAI', to: 'ओपन ए आई' },
    ],
  });
  assert.equal(r2.normalized, 'ओपन ए आई क्यूआर समाचार।');
  assert.deepEqual(Array.from(r2.ignored), []);

  // Per-call rule can disable an instance default for one call
  const r3 = await voice.speak('OpenAI समाचार।', {
    pronunciations: [{ from: 'OpenAI', to: 'ओपन एआई', enabled: false }],
  });
  assert.equal(r3.normalized, 'OpenAI समाचार।');

  // play() emits norm with substituted text while preserving original chunk.text
  const chunks = [];
  const pb = voice.play('OpenAI समाचार।', {
    pronunciations: [{ from: 'OpenAI', to: 'ओपन एआई' }],
  });
  pb.on('chunk', c => chunks.push(c));
  await flush();
  await flush();
  await flush();
  assert.equal(chunks.length, 1);
  assert.equal(chunks[0].text, 'OpenAI समाचार।');
  assert.equal(chunks[0].norm, 'ओपन एआई समाचार।');
  assert.deepEqual(Array.from(pb.ignored), []);
  pb.stop();
  await pb.done;

  // Dynamic update via addPronunciation / setPronunciations / clearPronunciations without reloading model
  const initCountBefore = postedToWorker.filter(m => m.type === 'init').length;
  voice.addPronunciation({ from: 'GPT', to: 'जीपीटी' });
  const r4 = await voice.speak('OpenAI GPT');
  assert.equal(r4.normalized, 'ओपन एआई जीपीटी');

  voice.clearPronunciations();
  assert.deepEqual(Array.from(voice.getPronunciations()), []);
  const r5 = await voice.speak('OpenAI GPT');
  assert.equal(r5.normalized, 'OpenAI GPT');
  assert.equal(postedToWorker.filter(m => m.type === 'init').length, initCountBefore, 'Updating rules must not reload model weights');

  voice.dispose();
}

// 6. Studio SakhiyaDictionary localStorage persistence and blocked-storage fallback
{
  const backing = new Map();
  const mockStorage = {
    getItem: k => (backing.has(k) ? backing.get(k) : null),
    setItem: (k, v) => { backing.set(k, String(v)); },
    removeItem: k => { backing.delete(k); },
  };

  const store1 = D.createStore({ storage: mockStorage });
  assert.equal(store1.getMode().mode, 'localStorage');
  const added = store1.save({ from: 'OpenAI', to: 'ओपन एआई', lang: 'ne', wholeWord: true, caseSensitive: false });
  assert.equal(added.ok, true);
  assert.equal(added.rules.length, 1);
  assert.ok(backing.has(D.STORAGE_KEY), 'Must persist under versioned localStorage key');

  // Simulate page reload with a fresh store instance
  const store2 = D.createStore({ storage: mockStorage });
  assert.equal(store2.list().length, 1);
  assert.equal(store2.list()[0].from, 'OpenAI');
  assert.equal(store2.getActiveRules().length, 1);

  // Toggle disable -> excluded from getActiveRules()
  const ruleId = store2.list()[0].id;
  store2.toggle(ruleId);
  assert.equal(store2.list()[0].enabled, false);
  assert.equal(store2.getActiveRules().length, 0);

  // Edit rule -> preserves id and updates fields
  store2.save({ id: ruleId, from: 'OpenAI', to: 'ओपन ए आई', lang: 'all', wholeWord: false, caseSensitive: true, enabled: true });
  assert.equal(store2.list().length, 1);
  assert.equal(store2.list()[0].to, 'ओपन ए आई');
  assert.equal(store2.list()[0].caseSensitive, true);
  assert.equal(store2.list()[0].wholeWord, false);

  // Delete rule
  store2.remove(ruleId);
  assert.equal(store2.list().length, 0);

  // Blocked localStorage fallback to in-memory storage
  const blockedStorage = {
    getItem() { throw new Error('SecurityError: storage blocked'); },
    setItem() { throw new Error('SecurityError: storage blocked'); },
    removeItem() { throw new Error('SecurityError: storage blocked'); },
  };
  const memStore = D.createStore({ storage: blockedStorage });
  assert.equal(memStore.getMode().mode, 'memory');
  assert.ok(memStore.getMode().fallbackReason);
  const memAdd = memStore.save({ from: 'QR', to: 'क्यूआर' });
  assert.equal(memAdd.ok, true);
  assert.equal(memStore.getActiveRules().length, 1);
  memStore.clear();
  assert.equal(memStore.list().length, 0);
}

// 7. Dictionary exportJson / exportTxt and importRules (JSON, TXT, dedup, validation, 1 MB guard)
{
  const makeMockStorage = () => {
    const backing = new Map();
    return {
      backing,
      getItem: k => (backing.has(k) ? backing.get(k) : null),
      setItem: (k, v) => { backing.set(k, String(v)); },
      removeItem: k => { backing.delete(k); },
    };
  };

  // Empty store export
  const emptyStore = D.createStore({ storage: makeMockStorage() });
  assert.equal(emptyStore.exportTxt(), '');
  assert.deepEqual(JSON.parse(emptyStore.exportJson()), { version: 1, rules: [] });

  // Populate store with mixed fields, Devanagari NFD input -> NFC output
  const s1 = D.createStore({ storage: makeMockStorage() });
  s1.save({ from: 'QR', to: 'क्यूआर', lang: 'ne', wholeWord: true, caseSensitive: false, enabled: true });
  s1.save({ from: 'OpenAI', to: 'ओपन एआई', lang: 'ne-en', wholeWord: false, caseSensitive: true, enabled: false });
  // NFD Devanagari (e.g. क + nukta or decomposed accent)
  const nfdWord = 'Cafe\u0301';
  s1.save({ from: nfdWord, to: 'क्याफे', lang: 'en', wholeWord: true, caseSensitive: false, enabled: true });

  const jsonOut = s1.exportJson();
  const parsedJson = JSON.parse(jsonOut);
  assert.equal(parsedJson.version, 1);
  assert.equal(parsedJson.rules.length, 3);
  assert.deepEqual(parsedJson.rules[0], {
    from: 'Café',
    to: 'क्याफे',
    caseSensitive: false,
    wholeWord: true,
    lang: 'en',
    enabled: true,
  });
  assert.deepEqual(parsedJson.rules[1], {
    from: 'OpenAI',
    to: 'ओपन एआई',
    caseSensitive: true,
    wholeWord: false,
    lang: 'ne-en',
    enabled: false,
  });

  // Round-trip JSON into an empty store with zero rule loss and preserved order
  const s2 = D.createStore({ storage: makeMockStorage() });
  const rtEmpty = s2.importRules(jsonOut, 'json');
  assert.equal(rtEmpty.ok, true);
  assert.equal(rtEmpty.added, 3);
  assert.equal(rtEmpty.updated, 0);
  assert.equal(rtEmpty.skipped, 0);
  assert.equal(s2.exportJson(), jsonOut, 'JSON export -> import into empty store must round-trip cleanly');

  // Round-trip JSON into a populated store: matching rules update in place preserving IDs
  const origIds = s2.list().map(r => r.id);
  const rtPop = s2.importRules('\uFEFF' + jsonOut, 'json');
  assert.equal(rtPop.ok, true);
  assert.equal(rtPop.added, 0);
  assert.equal(rtPop.updated, 3);
  assert.deepEqual(s2.list().map(r => r.id), origIds, 'In-place updates must preserve existing rule IDs');

  // Raw JSON array import + deduplication on (from, lang, caseSensitive) + prepend new rules
  const rawArrRes = s2.importRules(JSON.stringify([
    { from: 'NewTerm', to: 'नयाँ शब्द', lang: 'all' },
    { from: 'QR', to: 'क्यू आर', lang: 'ne', caseSensitive: false, wholeWord: false },
    { from: 'QR', to: 'cue are', lang: 'en', caseSensitive: false },
    { from: '', to: 'bad' },
    null,
  ]), 'json');
  assert.equal(rawArrRes.ok, true);
  assert.equal(rawArrRes.added, 2);
  assert.equal(rawArrRes.updated, 1);
  assert.equal(rawArrRes.skipped, 2);
  assert.equal(s2.list()[0].from, 'NewTerm', 'New imported rules must prepend to the list');
  assert.equal(s2.list()[1].from, 'QR');
  assert.equal(s2.list()[1].lang, 'en');
  const updatedNeQr = s2.list().find(r => r.from === 'QR' && r.lang === 'ne');
  assert.equal(updatedNeQr.to, 'क्यू आर');
  assert.equal(updatedNeQr.wholeWord, false);

  // exportTxt preserves Devanagari and Latin in NFC form, one "from => to" per line
  const txtOut = s1.exportTxt();
  assert.equal(txtOut, 'Café => क्याफे\nOpenAI => ओपन एआई\nQR => क्यूआर\n');

  // TXT import: supports =>, tabs, ignores blank lines and # comments, reports skipped lines
  const s3 = D.createStore({ storage: makeMockStorage() });
  s3.save({ from: 'Existing', to: 'पुरानो' });
  const existingId = s3.list()[0].id;
  const txtPayload = [
    '\uFEFF# Glossary header',
    '',
    '  # indented comment',
    'API => एपीआई',
    'SDK\tएसडीके',
    'Existing => नयाँ',
    'bad line without separator',
    ' => missing from',
    'missing to\t   ',
  ].join('\r\n');
  const txtRes = s3.importRules(txtPayload, 'txt');
  assert.equal(txtRes.ok, true);
  assert.equal(txtRes.added, 2);
  assert.equal(txtRes.updated, 1);
  assert.equal(txtRes.skipped, 3);
  assert.equal(s3.list().length, 3);
  assert.equal(s3.list()[0].from, 'API');
  assert.equal(s3.list()[1].from, 'SDK');
  assert.equal(s3.list()[2].id, existingId);
  assert.equal(s3.list()[2].to, 'नयाँ');

  // Validation errors leave existing rules untouched
  const beforeInvalid = s3.exportJson();
  const invalidPayloads = [
    ['malformed json', '{ bad json', 'json'],
    ['unsupported version', JSON.stringify({ version: 2, rules: [{ from: 'a', to: 'b' }] }), 'json'],
    ['non-array object', JSON.stringify({ foo: 'bar' }), 'json'],
    ['empty rules array', JSON.stringify({ version: 1, rules: [] }), 'json'],
    ['empty string', '   \r\n  ', 'txt'],
    ['comments only', '# just a comment\n\n', 'txt'],
    ['null byte binary', 'API => एपीआई\0bad', 'txt'],
    ['oversized > 1 MB', 'a => b\n'.repeat(200000), 'txt'],
  ];
  for (const [label, payload, fmt] of invalidPayloads) {
    const r = s3.importRules(payload, fmt);
    assert.equal(r.ok, false, `${label}: importRules must reject invalid payload`);
    assert.ok(r.error && r.error.length > 0, `${label}: must return actionable error message`);
    assert.equal(s3.exportJson(), beforeInvalid, `${label}: existing rules must stay untouched`);
  }
}

// 8. Studio DOM integration: Import/Export UI, syncVoicePronunciations, cancelBackgroundSynth, and inline Preview
{
  const html = source('index.html');
  assert.match(html, /id="dictImportBtn"/, 'docs/index.html must include #dictImportBtn');
  assert.match(html, /<input[^>]+type="file"[^>]+id="dictImportInput"[^>]+accept="\.json,\.txt/, 'docs/index.html must include hidden .json,.txt file input');
  assert.match(html, /id="dictExportJson"/, 'docs/index.html must include JSON export option');
  assert.match(html, /id="dictExportTxt"/, 'docs/index.html must include TXT export option');

  class FakeClassList {
    constructor(initial = '') { this._set = new Set(String(initial).split(/\s+/).filter(Boolean)); }
    add(...n) { n.forEach(x => this._set.add(x)); }
    remove(...n) { n.forEach(x => this._set.delete(x)); }
    contains(n) { return this._set.has(n); }
    toggle(n, force) {
      if (force === undefined) {
        if (this._set.has(n)) { this._set.delete(n); return false; }
        this._set.add(n); return true;
      }
      if (force) this._set.add(n); else this._set.delete(n);
      return !!force;
    }
  }

  class FakeEl {
    constructor(tag, id = '', cls = '') {
      this.tagName = String(tag || 'div').toUpperCase();
      this.id = id;
      this.className = cls;
      this.classList = new FakeClassList(cls);
      this.children = [];
      this.parentNode = null;
      this.dataset = {};
      this.attributes = new Map();
      this.listeners = new Map();
      this._innerHTML = '';
      this.textContent = '';
      this.value = '';
      this.checked = false;
      this.hidden = false;
      this.disabled = false;
      this.open = false;
      this.files = [];
      this.clicked = 0;
      this.onclick = null;
      this.onsubmit = null;
      this.onkeydown = null;
    }
    get innerHTML() { return this._innerHTML; }
    set innerHTML(val) {
      this._innerHTML = String(val);
      this.children = [];
      const msMatch = this._innerHTML.match(/class="([^"]*\bms\b[^"]*)"/);
      if (msMatch) {
        this.appendChild(new FakeEl('span', '', msMatch[1]));
      }
      const lblMatch = this._innerHTML.match(/class="act-lbl">([^<]*)</);
      if (lblMatch) {
        const lbl = new FakeEl('span', '', 'act-lbl');
        lbl.textContent = lblMatch[1];
        this.appendChild(lbl);
      }
    }
    get lastElementChild() { return this.children.length ? this.children[this.children.length - 1] : null; }
    appendChild(c) { c.parentNode = this; this.children.push(c); return c; }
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
    dispatchEvent(ev) {
      const event = Object.assign({ target: this, currentTarget: this, preventDefault() {} }, ev);
      const handler = this['on' + event.type];
      if (typeof handler === 'function') handler(event);
      const s = this.listeners.get(event.type);
      if (s) for (const fn of [...s]) fn(event);
    }
    click() {
      this.clicked++;
      if (typeof this.onclick === 'function') this.onclick({ target: this, currentTarget: this, preventDefault() {} });
      const s = this.listeners.get('click');
      if (s) for (const fn of [...s]) fn({ target: this, currentTarget: this, preventDefault() {} });
    }
    focus() {}
    contains(n) { return n === this || this.children.some(c => c.contains(n)); }
    closest(sel) {
      let cur = this;
      while (cur) {
        if (sel === '[role="tablist"]' && cur.getAttribute('role') === 'tablist') return cur;
        cur = cur.parentNode;
      }
      return null;
    }
    querySelector(sel) {
      const all = this.querySelectorAll(sel);
      return all.length ? all[0] : null;
    }
    querySelectorAll(sel) {
      const out = [];
      const match = n => {
        if (sel.startsWith('.')) return n.classList.contains(sel.slice(1));
        if (sel.startsWith('[data-action="') && sel.endsWith('"]')) {
          return n.dataset.action === sel.slice(14, -2);
        }
        if (sel === 'summary') return n.tagName === 'SUMMARY';
        return false;
      };
      const walk = n => {
        for (const c of n.children) {
          if (match(c)) out.push(c);
          walk(c);
        }
      };
      walk(this);
      return out;
    }
  }

  const root = new FakeEl('div', 'root');
  const byId = new Map();
  const reg = (tag, id, cls = '', parent = root) => {
    const n = new FakeEl(tag, id, cls);
    if (id) byId.set(id, n);
    parent.appendChild(n);
    return n;
  };

  const ta = reg('textarea', 'text');
  ta.value = 'Keep my main draft untouched.';
  const goBtn = reg('button', 'go');
  reg('span', '', 'ms i-play_arrow', goBtn);
  reg('span', 'golbl', '', goBtn);
  const player = reg('div', 'player');
  player.hidden = true;
  const playerToggle = reg('button', 'playerToggle', '', player);
  reg('span', '', 'ms i-pause', playerToggle);
  reg('button', 'playerReplay', '', player);
  reg('m3-wave', 'playerWave', '', player);
  reg('input', 'playerScrub', '', player);
  reg('span', 'playerTime', '', player);
  reg('p', 'playerMeta', '', player);
  const exportSplit = reg('div', 'exportSplit', '', player);
  const dl = reg('button', 'dl', '', exportSplit);
  reg('span', 'dlLbl', '', dl);
  reg('select', 'exportFmt', '', exportSplit);
  reg('div', 'devaPreview', '', player);
  reg('p', 'devaPreviewText', '', player);
  reg('p', 'msg');

  const tablist = reg('div', 'tablist');
  tablist.setAttribute('role', 'tablist');
  reg('button', 'tabSettings', 'on', tablist);
  reg('button', 'tabDictionary', '', tablist);
  reg('span', 'dictCount', 'tab-badge', tablist);
  reg('button', 'tabHistory', '', tablist);
  reg('span', 'historyCount', 'tab-badge', tablist);
  reg('div', 'settingsPanel');
  const dictPanel = reg('div', 'dictionaryPanel');
  reg('button', 'dictImportBtn', 'btn xs quiet', dictPanel);
  const dictImportInput = reg('input', 'dictImportInput', 'sr-only', dictPanel);
  const dictExportMenu = reg('details', 'dictExportMenu', 'menu', dictPanel);
  reg('summary', 'dictExportBtn', 'btn xs quiet', dictExportMenu);
  reg('button', 'dictExportJson', 'opt', dictExportMenu);
  reg('button', 'dictExportTxt', 'opt', dictExportMenu);
  const dictForm = reg('form', 'dictForm', '', dictPanel);
  reg('input', 'dictFrom', '', dictForm);
  reg('input', 'dictTo', '', dictForm);
  reg('select', 'dictLang', '', dictForm);
  const dictWholeWord = reg('input', 'dictWholeWord', '', dictForm);
  dictWholeWord.checked = true;
  reg('input', 'dictCaseSensitive', '', dictForm);
  reg('button', 'dictSaveBtn', '', dictForm);
  reg('button', 'dictCancelBtn', '', dictForm);
  reg('p', 'dictNotice', '', dictPanel);
  const dictList = reg('div', 'dictList', '', dictPanel);
  reg('span', 'dictUsage', '', dictPanel);
  reg('button', 'clearDict', '', dictPanel);
  const clearDictConfirm = reg('div', 'clearDictConfirm', '', dictPanel);
  reg('span', 'clearDictPrompt', '', clearDictConfirm);
  reg('button', 'confirmClearDict', '', clearDictConfirm);
  reg('button', 'cancelClearDict', '', clearDictConfirm);
  reg('div', 'dictStatus');

  const historyPanel = reg('div', 'historyPanel');
  reg('p', 'historyNotice', '', historyPanel);
  const historyList = reg('div', 'historyList', '', historyPanel);
  reg('span', 'historyUsage', '', historyPanel);
  reg('button', 'clearHistory', '', historyPanel);
  reg('div', 'historyStatus');

  const downloads = [];
  const createdUrls = new Map();
  const revokedUrls = [];
  let urlCounter = 0;

  const FakeURL = {
    createObjectURL(blob) {
      const u = `blob:mock-${++urlCounter}`;
      createdUrls.set(u, blob);
      return u;
    },
    revokeObjectURL(u) { revokedUrls.push(u); },
  };

  const audioInstances = [];
  class FakeAudio {
    constructor(src) {
      this.src = src;
      this.paused = true;
      this.currentTime = 0;
      this.onended = null;
      this.onpause = null;
      this.onplay = null;
      this.onerror = null;
      audioInstances.push(this);
    }
    play() {
      this.paused = false;
      if (this.onplay) this.onplay();
      return Promise.resolve();
    }
    pause() {
      this.paused = true;
      if (this.onpause) this.onpause();
    }
  }

  const backing = new Map();
  const mockStorage = {
    getItem: k => (backing.has(k) ? backing.get(k) : null),
    setItem: (k, v) => { backing.set(k, String(v)); },
    removeItem: k => { backing.delete(k); },
  };
  const studioDict = D.createStore({ storage: mockStorage });

  const syncedRules = [];
  const speakCalls = [];
  const mockVoice = {
    _disposed: false,
    setPronunciations(rules) { syncedRules.push(rules); },
    async speak(text, opts) {
      speakCalls.push({ text, opts });
      return {
        blob: () => new Blob([new Uint8Array([82, 73, 70, 70])], { type: 'audio/wav' }),
        url: () => FakeURL.createObjectURL(new Blob([new Uint8Array([82, 73, 70, 70])], { type: 'audio/wav' })),
      };
    },
  };

  let pbCancelCalls = 0;
  let pbStopCalls = 0;
  let activeMockPb = null;
  const body = new FakeEl('body');

  const doc = {
    body,
    querySelector(sel) {
      if (sel.startsWith('#')) return byId.get(sel.slice(1)) || null;
      if (sel === '#go .ms') return goBtn.querySelector('.ms');
      return null;
    },
    createElement(tag) {
      const node = new FakeEl(tag);
      if (tag === 'a') {
        const origClick = node.click.bind(node);
        node.click = () => {
          downloads.push({ href: node.href, download: node.download });
          origClick();
        };
      }
      return node;
    },
    addEventListener() {},
  };

  const studioCtx = vm.createContext({
    console, Promise, Map, Set, Math, Number, String, Array, Object, JSON, Date, Blob, Uint8Array, TextDecoder, TextEncoder,
    URL: FakeURL,
    Audio: FakeAudio,
    document: doc,
    localStorage: mockStorage,
    setTimeout,
    clearTimeout,
    requestAnimationFrame: () => 1,
    cancelAnimationFrame: () => {},
    addEventListener() {},
    $(sel) { return doc.querySelector(sel); },
    el(tag, cls, htmlStr) {
      const n = new FakeEl(tag, '', cls || '');
      if (htmlStr) n.innerHTML = htmlStr;
      return n;
    },
    TIERS: [{ id: 'sakhiya-laya', label: 'Sakhiya Laya', lang: 'ne', int8_bytes: 1000 }],
    renderTiers() {},
    st: { tier: 'sakhiya-laya' },
    tier() { return { id: 'sakhiya-laya', label: 'Sakhiya Laya', lang: 'ne' }; },
    sliderValues() { return { speed: 1.0 }; },
    voice: mockVoice,
    playback: null,
    stopPlayback() { if (studioCtx.playback) { studioCtx.playback.stop(); studioCtx.playback = null; } },
    setBusy() {},
    idleSpeakLabel: () => 'Speak',
    async getVoice() { return mockVoice; },
    async speak() {
      studioCtx.playback = activeMockPb;
    },
    Sakhiya: {
      models: { 'sakhiya-laya': { bytes: 1000, label: 'Sakhiya Laya' } },
      supportedExportFormats: () => ({ wav: true, mp3: true, opus: true }),
    },
    SakhiyaDictionary: studioDict,
    SakhiyaHistory: null,
    fmtBytes: b => `${b} B`,
  });
  studioCtx.window = studioCtx;
  vm.runInContext(source('studio.js'), studioCtx, { filename: 'studio.js' });

  // Start a mock main playback so we can verify import cancels background synth and preview stops playback
  activeMockPb = {
    playing: true,
    synthesizing: true,
    bufferingComplete: false,
    bufferedChunks: 1,
    totalChunks: 3,
    duration: 2,
    on() {},
    stop() { pbStopCalls++; this.playing = false; },
    cancel() { pbCancelCalls++; this.synthesizing = false; },
  };
  goBtn.click();
  for (let i = 0; i < 4; i++) await flush();

  // Import TXT file via hidden #dictImportInput
  const makeFile = (name, content, size) => {
    const bytes = content instanceof Uint8Array ? content : new TextEncoder().encode(String(content));
    return {
      name,
      size: typeof size === 'number' ? size : bytes.byteLength,
      arrayBuffer: async () => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
      text: async () => new TextDecoder('utf-8').decode(bytes),
    };
  };

  byId.get('dictImportBtn').click();
  assert.equal(dictImportInput.clicked, 1, 'Clicking #dictImportBtn must trigger #dictImportInput');

  dictImportInput.value = 'C:\\fakepath\\glossary.txt';
  dictImportInput.files = [makeFile('glossary.txt', 'OpenAI => ओपन एआई\nQR\tक्यूआर\ninvalid line')];
  dictImportInput.dispatchEvent({ type: 'change' });
  for (let i = 0; i < 5; i++) await flush();

  assert.equal(dictImportInput.value, '', 'File input value must reset after import');
  assert.equal(studioDict.list().length, 2);
  assert.equal(byId.get('dictCount').textContent, '2');
  assert.equal(byId.get('dictUsage').textContent, '2 active rules');
  assert.match(byId.get('dictNotice').textContent, /2 added, 0 updated, 1 skipped/);
  assert.equal(byId.get('dictNotice').classList.contains('is-error'), false);
  assert.match(byId.get('dictStatus').textContent, /2 added, 0 updated, 1 skipped/);
  assert.ok(pbCancelCalls >= 1, 'Importing rules must call cancelBackgroundSynth()');
  assert.ok(syncedRules.length >= 1 && syncedRules.at(-1).length === 2, 'Importing rules must call syncVoicePronunciations()');

  // Invalid file import must not mutate existing rules and must show an error in #dictNotice
  dictImportInput.files = [makeFile('broken.json', '{not valid json')];
  dictImportInput.dispatchEvent({ type: 'change' });
  for (let i = 0; i < 5; i++) await flush();
  assert.equal(studioDict.list().length, 2, 'Invalid JSON import must leave existing rules untouched');
  assert.equal(byId.get('dictNotice').classList.contains('is-error'), true);
  assert.match(byId.get('dictNotice').textContent, /Invalid JSON/i);

  // Oversized file (> 1 MB) must be rejected without mutating rules
  dictImportInput.files = [makeFile('huge.txt', 'a => b', 1024 * 1024 + 1)];
  dictImportInput.dispatchEvent({ type: 'change' });
  for (let i = 0; i < 5; i++) await flush();
  assert.equal(studioDict.list().length, 2);
  assert.equal(byId.get('dictNotice').classList.contains('is-error'), true);
  assert.match(byId.get('dictNotice').textContent, /1 MB/i);

  // Export JSON & Export TXT trigger downloads with exact filenames
  byId.get('dictExportJson').click();
  byId.get('dictExportTxt').click();
  assert.equal(downloads.length, 2);
  assert.equal(downloads[0].download, 'sakhiya-dictionary.json');
  assert.equal(downloads[1].download, 'sakhiya-dictionary.txt');
  const exportedJsonText = await createdUrls.get(downloads[0].href).text();
  const exportedTxtText = await createdUrls.get(downloads[1].href).text();
  assert.equal(JSON.parse(exportedJsonText).rules.length, 2);
  assert.equal(exportedTxtText, 'OpenAI => ओपन एआई\nQR => क्यूआर\n');

  // Inline rule Preview: disable rule first to confirm Preview still enables it for audition
  const firstRuleId = studioDict.list()[0].id;
  studioDict.toggle(firstRuleId);
  // Trigger re-render by clicking toggle in UI or importing same JSON? Let's toggle via card switch
  const cards = dictList.querySelectorAll('.dict-item');
  assert.equal(cards.length, 2);
  const firstCard = cards[0];
  const previewBtn = firstCard.querySelector('[data-action="preview"]');
  assert.ok(previewBtn, 'Each .dict-item card must include a Preview button');

  activeMockPb.playing = true;
  const stopCallsBeforePreview = pbStopCalls;
  const historyHtmlBefore = historyList.innerHTML;
  previewBtn.click();
  for (let i = 0; i < 5; i++) await flush();

  assert.ok(pbStopCalls > stopCallsBeforePreview, 'Preview must stop active main Studio playback before starting');
  assert.equal(speakCalls.length, 1);
  assert.equal(speakCalls[0].text, 'OpenAI');
  assert.equal(speakCalls[0].opts.pronunciations.length, 1);
  assert.equal(speakCalls[0].opts.pronunciations[0].from, 'OpenAI');
  assert.equal(speakCalls[0].opts.pronunciations[0].to, 'ओपन एआई');
  assert.equal(speakCalls[0].opts.pronunciations[0].enabled, true, 'Preview must speak with that rule enabled');
  assert.equal(previewBtn.getAttribute('aria-pressed'), 'true');
  assert.equal(previewBtn.classList.contains('is-playing'), true);
  assert.equal(previewBtn.querySelector('.act-lbl').textContent, 'Stop');
  assert.equal(ta.value, 'Keep my main draft untouched.', 'Preview must not alter #text');
  assert.equal(player.hidden, true, 'Preview must not alter #player');
  assert.equal(historyList.innerHTML, historyHtmlBefore, 'Preview must not alter #historyList');

  // Editing the previewed rule stops preview cleanly
  const editBtn = firstCard.querySelector('[data-action="edit"]');
  editBtn.click();
  assert.equal(audioInstances.at(-1).paused, true, 'Editing the previewed rule must stop preview playback');
  assert.ok(revokedUrls.length >= 1, 'Stopping preview must revoke blob URL');

  // Start preview again, then delete the previewed rule -> stops preview cleanly
  const cardsAfterEdit = dictList.querySelectorAll('.dict-item');
  cardsAfterEdit[0].querySelector('[data-action="preview"]').click();
  for (let i = 0; i < 5; i++) await flush();
  assert.equal(audioInstances.at(-1).paused, false);
  cardsAfterEdit[0].querySelector('[data-action="delete"]').click();
  assert.equal(audioInstances.at(-1).paused, true, 'Deleting the previewed rule must stop preview playback');
  assert.equal(studioDict.list().length, 1);
}

console.log('PASS: pronunciation alias substitution, Unicode boundaries, SDK/worker integration, Studio dictionary import/export/preview tests succeeded.');
