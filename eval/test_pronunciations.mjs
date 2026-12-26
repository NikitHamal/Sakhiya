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

console.log('PASS: pronunciation alias substitution, Unicode boundaries, SDK/worker integration, and Studio dictionary persistence tests succeeded.');
