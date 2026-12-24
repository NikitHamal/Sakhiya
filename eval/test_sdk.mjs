// Exercise the public SDK with a controllable worker and audio clock, without a browser.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { setImmediate as flush } from 'node:timers/promises';

const source = name => readFileSync(new URL('../docs/' + name, import.meta.url), 'utf8');
const nodes = new Set();
class Clock {
  currentTime = 0;
  createBuffer(_, length, rate) { return { duration: length / rate, copyToChannel() {} }; }
  createBufferSource() {
    return { connect() {}, start() { nodes.add(this); }, stop() {}, disconnect() { nodes.delete(this); } };
  }
  async close() {}
}
let response = 'audio', requests = 0, terminates = 0;
const workerLog = [];
let switchBehavior = 'ok';
class Worker {
  postMessage(msg) {
    const { id, type } = msg;
    workerLog.push(msg);
    if (type === 'cancel') return;
    if (type === 'speak') requests++;
    if (response === 'pending') return;
    if (type === 'switchModel') {
      if (switchBehavior === 'error') {
        queueMicrotask(() => this.onmessage({ data: { id, type: 'error', message: 'switch failed' } }));
        return;
      }
      queueMicrotask(() => this.onmessage({ data: { id, type: 'ready', info: { sampleRate: 24000, loadMs: 12, params: 1000000 } } }));
      return;
    }
    const data = type === 'init' ? { id, type: 'ready', info: { sampleRate: 24000 } }
      : { id, type: response, sr: 24000, wav: Float32Array.of(0.3, 0.2), message: 'render failed' };
    queueMicrotask(() => this.onmessage({ data }));
  }
  terminate() { terminates++; }
}
const env = vm.createContext({
  Worker, URL, Blob, AudioContext: Clock, performance, console, document: {},
  location: new URL('https://example.org/'), setTimeout: queueMicrotask,
  fetch: async file => ({ json: async () => JSON.parse(source(file)) })
});
env.window = env;
for (const file of ['g2p.js', 'voca_frontend.js', 'sakhiya.js']) vm.runInContext(source(file), env, { filename: file });
const { SK, Sakhiya } = env;
await SK.load();
for (const input of ['-५°C', '−5°C']) assert.equal(SK.expand(input), 'माइनस पाँच डिग्री सेल्सियस');
assert.equal(SK.expand('५ mg'), 'पाँच मिलिग्राम');
assert.equal(SK.expand('2.5mL'), 'दुई दशमलव पाँच मिलिलिटर');
assert.equal(SK.expand('२५ cm, १० mm, ६० km/h, 5 m/s, 512 MB, 16 GB, 2.4 GHz'), 'पच्चिस सेन्टिमिटर, दश मिलिमिटर, साठी किलोमिटर प्रति घण्टा, पाँच मिटर प्रति सेकेन्ड, पाँच सय बाह्र एमबी, सोह्र जिबी, दुई दशमलव चार गिगाहर्ज');
assert.equal(SK.expand('१०:३० बजे।'), 'दश बजेर तिस मिनेट।');
assert.equal(SK.expand('10:30 baje'), 'दश बजेर तिस मिनेट');
assert.equal(SK.expand('रु. ५०० र ने. रु. १२००'), 'पाँच सय रुपैयाँ र एक हजार दुई सय नेपाली रुपैयाँ');
assert.equal(SK.expandNepaliAbbreviations('रु. ५०० र ने. रु. १२००'), 'रु. ५०० र ने. रु. १२००');
assert.equal(SK.expandNepaliAbbreviations('ने. रु. र रु.'), 'नेपाली रुपैयाँ र रुपैयाँ');
assert.equal(SK.normalize('aaja 10:30 baje office ma wifi upload garnuhos'), 'आज दश बजेर तिस मिनेट अफिस म वाइफाइ अपलोड गर्नुहोस्');
assert.equal(SK.normalize('baje'), 'बजे');
const biRes = SK.vocaSymbolsBi('aaja 10:30 baje office ma upload garnuhos');
assert.ok(biRes.words.some(([w]) => w === 'आज'), 'Romanized aaja should map to आज in vocaSymbolsBi');
assert.ok(biRes.words.some(([w]) => w === 'गर्नुहोस्'), 'Romanized garnuhos should stay on Nepali path in vocaSymbolsBi');
assert.ok(biRes.words.some(([w]) => w === 'upload'), 'English loanword upload should take English path in vocaSymbolsBi');
assert.deepEqual(Array.from(SK.wordToPhones('भटमास')), ['bʱ','ʌ','ʈ','m','a','s']);
assert.deepEqual(Array.from(SK.wordToPhones('वाह')), ['w','a']);
assert.deepEqual(Array.from(SK.wordToPhones('कमजोर')), ['k','ʌ','m','dz','o','r']);
assert.deepEqual(Array.from(SK.wordToPhones('मजबुत')), ['m','ʌ','dz','b','u','t̪']);
assert.equal(SK.expand('३-५'), 'तीन देखि पाँच');
assert.doesNotMatch(SK.expand('२०८२-०१-१५'), /माइनस/);
// Gregorian (< 2050) vs Bikram Sambat (>= 2050) ISO dates
assert.equal(SK.expand('2026-12-24'), 'दुई हजार छब्बिस डिसेम्बर चौबिस');
assert.equal(SK.expand('2024-07-04'), 'दुई हजार चौबिस जुलाई चार');
assert.equal(SK.expand('2082-01-15'), 'दुई हजार बयासी साल बैशाख पन्ध्र गते');
assert.equal(SK.expand('२०८२-०१-१५'), 'दुई हजार बयासी साल बैशाख पन्ध्र गते');
// Plural acronyms in Nepali
assert.equal(SK.expand('APIs'), 'ए पी आईज');
assert.equal(SK.expand('GPUs'), 'जी पी युज');
assert.equal(SK.expand('CPUs'), 'सी पी युज');
assert.equal(SK.expand('URLs'), 'यु आर एलज');
assert.equal(SK.expand('PDFs'), 'पी डी एफज');
// English ordinals (1st to 21st) in Nepali
const ordWant = [
  ['1st', 'पहिलो'], ['2nd', 'दोस्रो'], ['3rd', 'तेस्रो'], ['4th', 'चौथो'], ['5th', 'पाँचौँ'],
  ['6th', 'छैटौँ'], ['7th', 'सातौँ'], ['8th', 'आठौँ'], ['9th', 'नवौँ'], ['10th', 'दशौँ'],
  ['11th', 'एघारौँ'], ['12th', 'बाह्रौँ'], ['13th', 'तेह्रौँ'], ['14th', 'चौधौँ'], ['15th', 'पन्ध्रौँ'],
  ['16th', 'सोह्रौँ'], ['17th', 'सत्रौँ'], ['18th', 'अठारौँ'], ['19th', 'उन्नाइसौँ'], ['20th', 'बिसौँ'],
  ['21st', 'एक्काइसौँ'],
];
for (const [inp, want] of ordWant) assert.equal(SK.expand(inp), want, inp);
// Latin abbreviations in Nepali and negative edge cases
assert.equal(SK.expand('No. 5'), 'नम्बर पाँच');
assert.equal(SK.expand('I said no.'), 'I said no.');
assert.equal(SK.expand('Dr. Sharma'), 'डाक्टर Sharma');
assert.equal(SK.expand('St. Xavier'), 'सेन्ट Xavier');
assert.equal(SK.expand('Main St.'), 'Main St.');
assert.equal(SK.expand('A.St. Xavier'), 'A.St. Xavier');

const voice = await Sakhiya.load();
const text = 'नेपाल '.repeat(500).trim();
const plan = Sakhiya.chunkText(text);
assert.ok(plan.every(c => c.text.length <= 240));
assert.equal(plan.map(c => c.text).join(' '), text);
const long = voice.play(text);
await flush();
assert.equal(requests, 2);
assert.equal(nodes.size, 2);
nodes.values().next().value.onended();
await flush();
assert.equal(requests, 3);
long.stop();
await long.done;
assert.equal(nodes.size, 0);
assert.equal(long.playing, false);
const natural = voice.play('नमस्ते।');
await flush();
assert.equal(natural.playing, true);
nodes.values().next().value.onended();
await natural.done;
assert.equal(natural.playing, false);
response = 'error';
const events = [];
const failed = voice.play('नमस्ते।').on('error', () => events.push('error')).on('end', () => events.push('end'));
await assert.rejects(failed.done, /render failed/);
assert.deepEqual(events, ['error']);

// switchModel reuses worker (zero terminate calls), cancels active playback, and recovers cleanly on error.
response = 'audio';
const active = voice.play(text);
await flush();
assert.equal(terminates, 0);
workerLog.length = 0;
await voice.switchModel({ model: 'micro-am2' });
assert.equal(terminates, 0, 'switchModel must not terminate the worker');
assert.equal(voice.model, 'micro-am2');
assert.equal(active.playing, false);
assert.ok(workerLog.some(m => m.type === 'cancel'), 'switchModel should cancel active playback group');
assert.ok(workerLog.some(m => m.type === 'switchModel' && m.modelUrl === 'https://huggingface.co/NikitHamal/sakhiya-2-lite/resolve/main/' && m.fallbackModelUrl === 'https://example.org/models/micro-am2/'));

switchBehavior = 'error';
await assert.rejects(voice.switchModel({ model: 'nano' }), /switch failed/);
assert.equal(voice.model, null, 'Failed switchModel must clear voice.model');
assert.equal(terminates, 0, 'Failed switchModel must keep worker alive for recovery');

switchBehavior = 'ok';
await voice.switchModel({ model: 'femto' });
assert.equal(voice.model, 'femto', 'Subsequent switchModel after failure must recover cleanly');
await assert.rejects(voice.switchModel({ model: 'does-not-exist' }), /Unknown model/);

response = 'pending';
const pending = voice.speak('नमस्ते।');
voice.dispose();
assert.equal(terminates, 1, 'dispose must terminate the worker exactly once');
await assert.rejects(pending, /disposed/);
await assert.rejects(voice.speak('नमस्ते।'), /disposed/);
await assert.rejects(voice.switchModel({ model: 'v2b' }), /disposed/);

// Direct worker tests: variadic importScripts, concurrent init, single normalizeAsync wrap, queue serialization, and mid-load error recovery.
{
  const importCalls = [];
  const posted = [];
  const timeline = [];
  let frontendLoads = 0, preloadCalls = 0, normalizeCalls = 0, synthCalls = 0;
  let resolveFrontend, resolveConfig, resolveSpeak;
  let failSwitchModel = false;

  let releasedSessions = [];
  const workerEnv = vm.createContext({
    console, URL, Promise, Map, Set, Float32Array, Uint8Array, performance,
    postMessage(msg) { posted.push(msg); },
    importScripts(...urls) {
      importCalls.push(urls);
      workerEnv.SK = {
        load(url) {
          frontendLoads++;
          timeline.push('frontend:' + url);
          return new Promise(r => { resolveFrontend = r; });
        },
        expand(t) { return t; },
        async normalizeAsync(t) { normalizeCalls++; return t; },
      };
      workerEnv.STYLES = { neutral: { pause_scale: 1, pitch_scale: 1, pitch_shift: 0, energy_scale: 1 } };
      workerEnv.MC = { registerModel() {} };
      workerEnv.SakhiyaGGUF = {
        preload(wasmBase) {
          preloadCalls++;
          timeline.push('preload:' + wasmBase);
          return Promise.resolve({ wasmBase });
        },
      };
      workerEnv.SakhiyaWeb = class {
        constructor() { this.sess = {}; this.cfg = null; this.loadMs = 5; }
        async init(_variant, modelUrl) {
          timeline.push('tts.init:' + modelUrl);
          if (failSwitchModel) throw new Error('sv_init_from_buffer failed');
          this.sess.single = { inputNames: ['dur_mult'], dispose() { releasedSessions.push('single:' + modelUrl); } };
          this.sess.c_enc = { async release() { releasedSessions.push('c_enc:' + modelUrl); } };
          this.sess.c_dec = { async release() { releasedSessions.push('c_dec:' + modelUrl); } };
        }
        clearSpeech(wav) { return wav; }
        async say(s) {
          synthCalls++;
          timeline.push('speak:start:' + s);
          if (resolveSpeak === 'wait') {
            await new Promise(r => { resolveSpeak = r; });
          }
          timeline.push('speak:end:' + s);
          return { wav: Float32Array.of(0.1, 0.2), sr: 24000, norm: s, phones: 'p' };
        }
      };
    },
    fetch(url) {
      timeline.push('fetch:' + url);
      if (url.includes('broken')) {
        return Promise.resolve({ ok: false, status: 500 });
      }
      if (resolveConfig === 'wait') {
        return new Promise(r => {
          resolveConfig = () => r({
            ok: true,
            async json() { return { sample_rate: 24000, params: 42, model_rev: 'r1', single_graph: true }; },
          });
        });
      }
      return Promise.resolve({
        ok: true,
        async json() { return { sample_rate: 24000, params: 42, model_rev: 'r1', single_graph: true }; },
      });
    },
  });
  workerEnv.self = workerEnv;
  vm.runInContext(source('sakhiya-worker.js'), workerEnv, { filename: 'sakhiya-worker.js' });

  // 1. Cold init: 1 variadic importScripts call with 9 scripts, and concurrent frontend/config start with config-gated GGUF preload.
  resolveConfig = 'wait';
  workerEnv.onmessage({ data: { type: 'init', id: 1, base: 'https://example.org/', ort: 'https://ort.test/', v: '107', modelUrl: 'https://example.org/models/v2b/' } });
  await flush();
  assert.equal(importCalls.length, 1, 'Expected a single variadic importScripts call');
  assert.equal(importCalls[0].length, 9, 'Expected all 9 worker scripts in one importScripts call');
  assert.ok(timeline.includes('frontend:https://example.org/data/frontend.json'), 'Expected frontend.json load to start before config resolves');
  assert.ok(timeline.includes('fetch:https://example.org/models/v2b/config.json'), 'Expected config.json fetch to start concurrently with frontend.json');
  assert.ok(!timeline.includes('preload:https://example.org/wasm/'), 'Expected WASM preload to wait for config.json gating');
  assert.ok(!posted.some(m => m.type === 'ready'), 'Worker must not post ready until all three concurrent tasks finish');

  resolveFrontend();
  resolveConfig();
  await flush();
  await flush();
  assert.ok(timeline.includes('preload:https://example.org/wasm/'), 'Expected WASM preload to run for GGUF single_graph tier after config.json resolves');
  assert.ok(posted.some(m => m.type === 'ready' && m.id === 1), 'Worker must post ready once frontend, preload, and model init finish');
  const wrappedNormalize = workerEnv.SK.normalizeAsync;

  // 2. Serialize switchModel behind in-flight speak; no script/frontend/preload reloads; normalizeAsync wrapper not stacked; all sessions released.
  timeline.length = 0;
  resolveSpeak = 'wait';
  workerEnv.onmessage({ data: { type: 'speak', id: 2, text: 'पहिलो', opts: {}, group: 1 } });
  workerEnv.onmessage({ data: { type: 'switchModel', id: 3, modelUrl: 'https://example.org/models/micro-am2/' } });
  await flush();
  assert.ok(timeline.includes('speak:start:पहिलो'));
  assert.ok(!timeline.some(e => e.startsWith('fetch:https://example.org/models/micro-am2/')), 'switchModel must wait for in-flight speak to finish');

  resolveSpeak();
  await flush();
  await flush();
  const speakEndIdx = timeline.indexOf('speak:end:पहिलो');
  const switchFetchIdx = timeline.indexOf('fetch:https://example.org/models/micro-am2/config.json');
  assert.ok(speakEndIdx >= 0 && switchFetchIdx > speakEndIdx, 'switchModel must run strictly after in-flight speak completes');
  assert.ok(posted.some(m => m.type === 'ready' && m.id === 3));
  assert.deepEqual(releasedSessions, [
    'single:https://example.org/models/v2b/',
    'c_enc:https://example.org/models/v2b/',
    'c_dec:https://example.org/models/v2b/',
  ], 'switchModel must release/dispose all entries in tts.sess');
  assert.equal(importCalls.length, 1, 'switchModel must not re-import worker scripts');
  assert.equal(frontendLoads, 1, 'switchModel must not reload data/frontend.json');
  assert.equal(preloadCalls, 1, 'switchModel must not re-preload WASM');
  assert.equal(workerEnv.SK.normalizeAsync, wrappedNormalize, 'normalizeAsync wrapper must only install once per worker lifetime');

  // 3. Failed switchModel marks model unready so speak fails cleanly, then next switchModel recovers.
  failSwitchModel = true;
  workerEnv.onmessage({ data: { type: 'switchModel', id: 4, modelUrl: 'https://example.org/models/nano/' } });
  workerEnv.onmessage({ data: { type: 'speak', id: 5, text: 'फेल', opts: {}, group: 2 } });
  await flush();
  await flush();
  assert.ok(posted.some(m => m.type === 'error' && m.id === 4 && /sv_init_from_buffer failed/.test(m.message)));
  assert.ok(posted.some(m => m.type === 'error' && m.id === 5 && /Model is not loaded/.test(m.message)));

  failSwitchModel = false;
  workerEnv.onmessage({ data: { type: 'switchModel', id: 6, modelUrl: 'https://example.org/models/femto/' } });
  workerEnv.onmessage({ data: { type: 'speak', id: 7, text: 'ठिक', opts: {}, group: 3 } });
  await flush();
  await flush();
  assert.ok(posted.some(m => m.type === 'ready' && m.id === 6));
  assert.ok(posted.some(m => m.type === 'audio' && m.id === 7));
  assert.equal(workerEnv.SK.normalizeAsync, wrappedNormalize, 'normalizeAsync wrapper must remain unstacked after recovery');
}

// ---- Regression tests: frontend.json F.direct !-prefix removal & abbreviation-preserving splitting ----
{
  const frontend = JSON.parse(source('data/frontend.json'));
  const bangEntries = Object.entries(frontend.direct || {}).filter(([, v]) => typeof v === 'string' && v.startsWith('!'));
  assert.equal(bangEntries.length, 0, `Expected 0 !-prefixed entries in frontend.json F.direct, found ${bangEntries.length}`);
  assert.equal(SK.normalize('bank'), 'बैंक');
  assert.equal(SK.normalize('bike'), 'बाइक');
  assert.equal(SK.normalize('bihe'), 'बिहे');
  assert.doesNotMatch(SK.normalize('ma aaja bank gaye'), /!/, 'Romanized Nepali normalization must not inject literal "!" mid-sentence');

  const prosEnv = vm.createContext({ window: { SK: {} }, console, Float32Array, Math, BigInt });
  prosEnv.globalThis = prosEnv;
  vm.runInContext(source('prosody.js'), prosEnv, { filename: 'prosody.js' });
  const splitAbbr = prosEnv.window.SK.splitText('डा. राम बहादुर आज बि. सं. २०८२ मा आए। अर्को वाक्य।');
  assert.equal(splitAbbr.length, 1);
  assert.equal(splitAbbr[0].length, 2, 'Abbreviation periods (डा., बि. सं.) must not split sentences');
  assert.equal(splitAbbr[0][0][0], 'डा. राम बहादुर आज बि. सं. २०८२ मा आए।');
  assert.equal(splitAbbr[0][1][0], 'अर्को वाक्य।');
}

console.log('PASS: Nepali normalization, playback lifecycle, bounded scheduling, switchModel, parallel worker init, and disposal');


// ---- Regression tests: streaming progress, Roman forwarding, norm payload, and pause/resume/seek/replay ----
{
  // 1. MC.get() streaming progress (determinate + cached + indeterminate)
  const buckets = new Map();
  const mockCaches = {
    async open(name) {
      if (!buckets.has(name)) buckets.set(name, new Map());
      const store = buckets.get(name);
      return {
        async match(req) { const key = typeof req === 'string' ? req : req.url; return store.get(key); },
        async put(req, res) { const key = typeof req === 'string' ? req : req.url; store.set(key, res); },
        async keys() { return [...store.keys()].map(url => ({ url })); },
        async delete(req) { const key = typeof req === 'string' ? req : req.url; return store.delete(key); }
      };
    }
  };
  let mcFetches = 0;
  const makeStreamResp = (chunks, contentLength) => ({
    ok: true,
    status: 200,
    headers: { get: k => (k.toLowerCase() === 'content-length' ? contentLength : 'application/octet-stream') },
    body: {
      getReader() {
        let idx = 0;
        return {
          async read() {
            if (idx >= chunks.length) return { done: true, value: undefined };
            return { done: false, value: chunks[idx++] };
          }
        };
      }
    },
    async arrayBuffer() {
      const total = chunks.reduce((n, c) => n + c.byteLength, 0);
      const out = new Uint8Array(total);
      let off = 0;
      for (const c of chunks) { out.set(c, off); off += c.byteLength; }
      return out.buffer;
    }
  });
  class SimpleResp {
    constructor(buf, init = {}) { this._buf = buf; this.headers = { get: k => (init.headers || {})[k.toLowerCase()] || null }; }
    async arrayBuffer() { return this._buf; }
  }
  const mcEnv = vm.createContext({
    URL, Map, Uint8Array, ArrayBuffer, console,
    location: new URL('https://example.org/'),
    navigator: {},
    caches: mockCaches,
    Response: SimpleResp,
    fetch: async url => {
      mcFetches++;
      const c1 = new Uint8Array(400).fill(1), c2 = new Uint8Array(600).fill(2);
      if (String(url).includes('indeterminate')) return makeStreamResp([c1, c2], null);
      return makeStreamResp([c1, c2], '1000');
    }
  });
  mcEnv.window = mcEnv;
  vm.runInContext(source('modelcache.js'), mcEnv, { filename: 'modelcache.js' });

  const detEvents = [];
  const detBuf = await mcEnv.MC.get('https://example.org/models/v2b/model.q8_0.gguf', false, p => detEvents.push(p));
  assert.equal(detBuf.byteLength, 1000);
  assert.equal(mcFetches, 1);
  assert.deepEqual(detEvents.map(e => [e.loaded, e.total, e.cached]), [[0, 1000, false], [400, 1000, false], [1000, 1000, false]]);

  const hitEvents = [];
  const hitBuf = await mcEnv.MC.get('https://example.org/models/v2b/model.q8_0.gguf', p => hitEvents.push(p));
  assert.equal(hitBuf.byteLength, 1000);
  assert.equal(mcFetches, 1);
  assert.deepEqual(hitEvents.map(e => [e.loaded, e.total, e.cached]), [[1000, 1000, true]]);

  const indetEvents = [];
  const indetBuf = await mcEnv.MC.get('https://example.org/models/v2b/indeterminate.gguf', p => indetEvents.push(p));
  assert.equal(indetBuf.byteLength, 1000);
  assert.deepEqual(indetEvents.map(e => [e.loaded, e.total]), [[0, 0], [400, 0], [1000, 0]]);

  // 2. Voice status/Roman forwarding, norm on chunk events, and pause/resume/seek/replay without re-synthesis
  const activeNodes = new Set();
  const startedArgs = [];
  class PlayerClock {
    currentTime = 0;
    createBuffer(_, length, rate) { return { duration: length / rate, sampleRate: rate, copyToChannel() {}, getChannelData() { return new Float32Array(length); } }; }
    createBufferSource() {
      return {
        connect() {},
        start(when, offset = 0) { startedArgs.push({ when, offset }); activeNodes.add(this); },
        stop() {},
        disconnect() { activeNodes.delete(this); }
      };
    }
    async close() {}
  }
  let synthCalls = 0, lastWorker = null;
  class ProgressWorker {
    constructor() { lastWorker = this; }
    postMessage({ id, type, text }) {
      if (type === 'cancel') return;
      if (type === 'init') {
        queueMicrotask(() => {
          this.onmessage({ data: { id, type: 'status', stage: 'runtime' } });
          this.onmessage({ data: { id, type: 'status', stage: 'model', loaded: 5242880, total: 10509312, cached: false } });
          this.onmessage({ data: { id, type: 'ready', info: { sampleRate: 24000, loadMs: 420 } } });
        });
        return;
      }
      if (type === 'speak') {
        synthCalls++;
        const wav = new Float32Array(24000).fill(0.25);
        const norm = text.includes('ma ghar') ? 'म घर जाँदै छु।' : 'आज मौसम राम्रो छ।';
        queueMicrotask(() => {
          this.onmessage({ data: { id, type: 'audio', sr: 24000, wav, norm, ms: 50 } });
        });
      }
    }
    terminate() {}
  }
  const clockInst = { current: null };
  class TrackingClock extends PlayerClock { constructor() { super(); clockInst.current = this; } }
  const pEnv = vm.createContext({
    Worker: ProgressWorker, URL, Blob, AudioContext: TrackingClock, performance, console, document: {},
    location: new URL('https://example.org/'), setTimeout: queueMicrotask
  });
  pEnv.window = pEnv;
  vm.runInContext(source('sakhiya.js'), pEnv, { filename: 'sakhiya.js' });

  const statusLog = [];
  const pVoice = await pEnv.Sakhiya.load({ onStatus: (stage, detail) => statusLog.push({ stage, detail }) });
  assert.equal(statusLog[0].stage, 'runtime');
  assert.equal(statusLog[1].stage, 'model');
  assert.equal(statusLog[1].detail.loaded, 5242880);
  assert.equal(statusLog[1].detail.total, 10509312);

  // Forward Roman state & progress after load() has resolved
  lastWorker.onmessage({ data: { type: 'roman', state: 'loading', loaded: 4000000, total: 20000000 } });
  lastWorker.onmessage({ data: { type: 'roman', state: 'ready' } });
  lastWorker.onmessage({ data: { type: 'roman', state: 'fallback' } });
  assert.deepEqual(statusLog.slice(2).map(x => [x.stage, x.detail.state]), [['roman', 'loading'], ['roman', 'ready'], ['roman', 'fallback']]);

  const chunkEvents = [];
  const pb = pVoice.play('ma ghar jadai chu. aja mausam ramro cha.');
  pb.on('chunk', e => chunkEvents.push(e));
  await flush();
  assert.equal(synthCalls, 2);
  assert.equal(chunkEvents.length, 2);
  assert.equal(chunkEvents[0].norm, 'म घर जाँदै छु।');
  assert.equal(chunkEvents[1].norm, 'आज मौसम राम्रो छ।');
  assert.ok(pb.duration > 2.0);

  // Pause -> seek -> resume without extra worker synthesis
  clockInst.current.currentTime = 0.42;
  pb.pause();
  assert.equal(pb.playing, false);
  assert.equal(pb.paused, true);
  assert.equal(activeNodes.size, 0);
  pb.seek(0.6);
  assert.equal(pb.currentTime, 0.6);
  startedArgs.length = 0;
  pb.resume();
  await flush();
  assert.equal(pb.playing, true);
  assert.equal(synthCalls, 2, 'resume after seek must not invoke worker synthesis');
  assert.ok(Math.abs(startedArgs[0].offset - 0.6) < 1e-6);

  // Finish naturally, then replay without extra synthesis
  for (const n of [...activeNodes]) n.onended();
  await pb.done;
  assert.equal(pb.playing, false);
  startedArgs.length = 0;
  pb.replay();
  await flush();
  assert.equal(pb.playing, true);
  assert.equal(startedArgs[0].offset, 0);
  assert.equal(synthCalls, 2, 'replay must not invoke worker synthesis');
  pb.stop();
  pVoice.dispose();
  console.log('PASS: streaming progress, Roman forwarding, norm payload, and inline playback controls');
}

// English G2P, lexicon caching, and sakhiya-laya-en manifest/CDN parity tests
{
  // 1. Lexicon loading uses window.MC.get when available
  const mcUrls = [];
  const lexEnv = vm.createContext({
    console, URL, TextDecoder,
    MC: {
      async get(u) {
        mcUrls.push(u);
        return new TextEncoder().encode("example\tɪ ɡ z ˈæ m p əl\n");
      }
    }
  });
  lexEnv.window = lexEnv;
  lexEnv.SK = { F: { symbols: [] }, normalize: s => s, wordToPhones: () => [] };
  vm.runInContext(source('voca_frontend.js'), lexEnv, { filename: 'voca_frontend.js' });
  const ok = await lexEnv.SK.loadEnLexicon('https://example.org/data/en_lexicon.tsv');
  assert.equal(ok, true, 'loadEnLexicon should succeed via window.MC.get');
  assert.deepEqual(mcUrls, ['https://example.org/data/en_lexicon.tsv']);

  // 2. Load full en_lexicon.tsv and verify 0 spurious post-punctuation <sp>, abbreviations, and acronyms
  const enLexText = source('data/en_lexicon.tsv');
  assert.ok(SK.setEnLexicon(enLexText) > 100000, 'en_lexicon.tsv should load >100k entries');

  // 2b. The packed dictionary gives the same phonemes as the .tsv, and the .tsv is read where the packed one cannot be
  {
    const packUrl = 'https://example.org/data/en_lexicon.bin.gz', tsvUrl = 'https://example.org/data/en_lexicon.tsv';
    const open = async (extra, packed = readFileSync(new URL('../docs/data/en_lexicon.bin.gz', import.meta.url))) => {
      const urls = [];
      const env = vm.createContext({ console, URL, TextDecoder, ...extra,
        MC: { async get(u) { urls.push(u); if (u === packUrl && !packed) throw new Error('HTTP 404'); return u === packUrl ? packed : new TextEncoder().encode(enLexText); } } });
      env.window = env;
      env.SK = { F: { symbols: [] }, normalize: s => s, wordToPhones: () => [] };
      vm.runInContext(source('voca_frontend.js'), env, { filename: 'voca_frontend.js' });
      assert.equal(await env.SK.loadEnLexicon(tsvUrl), true);
      return { urls, say: w => { const v = env.SK.vocaSymbolsEn(w); return v.sym.join(' ') + Array.from(v.stress).join(''); } };
    };
    const modern = { DecompressionStream, Response };
    const small = await open(modern), old = await open({}), missing = await open(modern, null), broken = await open(modern, Buffer.from('not gzip'));
    assert.deepEqual(small.urls, [packUrl], 'only the packed dictionary is downloaded');
    assert.deepEqual(old.urls, [tsvUrl], 'a browser that cannot unpack reads the .tsv');
    assert.deepEqual(missing.urls, [packUrl, tsvUrl]);
    assert.deepEqual(broken.urls, [packUrl, tsvUrl]);
    const words = enLexText.split('\n').filter(Boolean).map(l => l.split('\t')[0]);
    const some = words.filter((_, i) => i % 40 === 0).concat(words[0], words.at(-1), "we're", "didn't", 'fifteen', 'really', 'colonel', 'psychology', 'zzxqv', 'walked', 'readings');
    for (const w of some) for (const other of [small, missing, broken]) assert.equal(other.say(w), old.say(w), w);
  }

  // "no." is "number" only before a number
  assert.equal(SK.normalizeEn('I said no. Yes or no.'), 'I said no. Yes or no.');
  assert.equal(SK.normalizeEn('No. 5 on page no. 12 and No.7'), 'Number five on page Number twelve and Number seven');

  // Money, commas after numbers, units, decades. nvda/tests/test_text.py holds the add-on to the same list.
  const reading = JSON.parse(readFileSync(new URL('./fixtures/number_reading.json', import.meta.url), 'utf8'));
  for (const [text, want] of [...reading.en, ['10 am', 'ten a m'], ['3:00 pm', 'three p m'], ['5k', 'five k'], ['v2', 'v two']]) {
    assert.equal(SK.normalizeEn(text).toLowerCase(), want.toLowerCase(), text);
  }
  for (const [text, want] of reading.ne) assert.equal(SK.normalize(text), want, text);

  const enPunct = new Set([",",".","?","!",";",":","\"","'","(",")","—","…"]);
  const punctTests = [
    "Honestly, I think that sounds like a fantastic idea. Let's give it a try!",
    "Wait: is the min. value 5 and the max. value 100?",
    "She said, \"I'll arrive at 9:05 a.m., e.g. before the meeting starts.\"",
    "On-device synthesis (fast, offline) — no server needed; try it… right now!",
  ];
  for (const s of punctTests) {
    const { sym } = SK.vocaSymbolsEn(s);
    for (let i = 0; i + 1 < sym.length; i++) {
      assert.ok(!(enPunct.has(sym[i]) && sym[i + 1] === '<sp>'),
        `Spurious <sp> after '${sym[i]}' in: ${s}`);
    }
  }

  // Abbreviations including min. and max.
  const normAbbr = SK.normalizeEn("Dr. Smith set min. 5 and max. 100, approx. 50 avg. in Sept. at 3:30 p.m.");
  assert.match(normAbbr, /\bDoctor\b/i);
  assert.match(normAbbr, /\bminute\b/i);
  assert.match(normAbbr, /\bmaximum\b/i);
  assert.match(normAbbr, /\bapproximately\b/i);
  assert.match(normAbbr, /\baverage\b/i);
  assert.match(normAbbr, /\bSeptember\b/i);
  assert.match(normAbbr, /\bp m\b/i);

  // Known acronyms (including alphanumeric INT8/FP16/MP3 and plural APIs/GPUs/CPUs/URLs/PDFs)
  const normAcro = SK.normalizeEn("Our APIs, GPUs, CPUs, URLs, and PDFs use JSON, ONNX, WASM, INT8, FP16, and MP3.");
  assert.match(normAcro, /\bA P I's\b/);
  assert.match(normAcro, /\bG P U's\b/);
  assert.match(normAcro, /\bC P U's\b/);
  assert.match(normAcro, /\bU R L's\b/);
  assert.match(normAcro, /\bP D F's\b/);
  assert.match(normAcro, /\bJ S O N\b/);
  assert.match(normAcro, /\bO N N X\b/);
  assert.match(normAcro, /\bI N T eight\b/);
  assert.match(normAcro, /\bF P sixteen\b/);
  assert.match(normAcro, /\bM P three\b/);

  // ISO dates in English normalization
  assert.equal(SK.normalizeEn("Release date: 2026-12-24."), "Release date: December twenty fourth, twenty twenty six.");
  assert.equal(SK.normalizeEn("2024-07-04"), "July fourth, twenty twenty four");
  const isoSyms = SK.vocaSymbolsEn("2026-12-24");
  assert.ok(isoSyms.words.some(([w]) => w.toLowerCase() === 'december') && !isoSyms.words.some(([w]) => w.includes('-')),
    `ISO date must tokenize cleanly in vocaSymbolsEn, got: ${JSON.stringify(isoSyms.words)}`);

  // OOV vowel-containing all-caps acronyms (AWS, OAUTH, EKS) spelled letter-by-letter
  const awsSyms = SK.vocaSymbolsEn("AWS").sym;
  assert.ok(awsSyms.includes('eɪ') && awsSyms.includes('d') && awsSyms.includes('b') && awsSyms.includes('uː') && awsSyms.includes('s'),
    `Expected AWS to be spelled out, got: ${awsSyms.join(' ')}`);
  const oauthSyms = SK.vocaSymbolsEn("OAUTH").sym;
  assert.ok(oauthSyms.includes('oʊ') && oauthSyms.includes('eɪ') && oauthSyms.includes('j') && oauthSyms.includes('uː'),
    `Expected OAUTH to be spelled out, got: ${oauthSyms.join(' ')}`);

  // AI variants and letter-A acronyms must pronounce 'A' as /eɪ/ smoothly without <sp> between letters, while article 'a'/'A' stays /ə/
  assert.deepEqual(Array.from(SK.vocaSymbolsEn("AI").sym), ['<bos>', 'eɪ', 'aɪ', '<eos>']);
  assert.deepEqual(Array.from(SK.vocaSymbolsEn("A.I.").sym), ['<bos>', 'eɪ', 'aɪ', '<eos>']);
  assert.deepEqual(Array.from(SK.vocaSymbolsEn("AI's").sym), ['<bos>', 'eɪ', 'aɪ', 'z', '<eos>']);
  assert.deepEqual(Array.from(SK.vocaSymbolsEn("AIs").sym), ['<bos>', 'eɪ', 'aɪ', 'z', '<eos>']);
  assert.deepEqual(Array.from(SK.vocaSymbolsEn("ai").sym), ['<bos>', 'eɪ', 'aɪ', '<eos>']);
  assert.deepEqual(Array.from(SK.vocaSymbolsEn("AI").sym), Array.from(SK.vocaSymbolsEn("ai").sym));
  assert.deepEqual(Array.from(SK.vocaSymbolsEn("OpenAI").sym), ['<bos>', 'oʊ', 'p', 'ə', 'n', 'eɪ', 'aɪ', '<eos>']);
  assert.deepEqual(Array.from(SK.vocaSymbolsEn("GenAI").sym), ['<bos>', 'dʒ', 'ɛ', 'n', 'eɪ', 'aɪ', '<eos>']);
  assert.deepEqual(Array.from(SK.vocaSymbolsEn("API").sym), ['<bos>', 'eɪ', 'p', 'iː', 'aɪ', '<eos>']);
  assert.deepEqual(Array.from(SK.vocaSymbolsEn("APIs").sym), ['<bos>', 'eɪ', 'p', 'iː', 'aɪ', 'z', '<eos>']);
  assert.deepEqual(Array.from(SK.vocaSymbolsEn("USA").sym), ['<bos>', 'j', 'uː', 'ɛ', 's', 'eɪ', '<eos>']);
  assert.equal(Array.from(SK.vocaSymbolsEn("3:30 a.m.").sym).slice(-4).join(' '), 'eɪ ɛ m <eos>');
  assert.deepEqual(Array.from(SK.vocaSymbolsEn("a cat").sym), ['<bos>', 'ə', '<sp>', 'k', 'æ', 't', '<eos>']);
  assert.deepEqual(Array.from(SK.vocaSymbolsEn("A cat").sym), ['<bos>', 'ə', '<sp>', 'k', 'æ', 't', '<eos>']);
  const sentAiSyms = Array.from(SK.vocaSymbolsEn("The AI model uses an API").sym).join(' ');
  assert.ok(sentAiSyms.includes('<sp> eɪ aɪ <sp>') && sentAiSyms.endsWith('<sp> eɪ p iː aɪ <eos>'),
    `Expected <sp> around AI/API but not inside them, got: ${sentAiSyms}`);

  // 3. sakhiya-laya-en config model_rev, HF CDN routing, and decimal MB sizing
  const enCfg = JSON.parse(source('models/sakhiya-laya-en/config.json'));
  assert.ok(typeof enCfg.model_rev === 'string' && enCfg.model_rev.length >= 8, 'sakhiya-laya-en config.json must define opaque model_rev');
  response = 'audio';
  workerLog.length = 0;
  const enVoice = await Sakhiya.load({ model: 'sakhiya-laya-en' });
  const initMsg = workerLog.find(m => m.type === 'init');
  assert.equal(initMsg.modelUrl, 'https://huggingface.co/NikitHamal/sakhiya-laya-en/resolve/main/');
  enVoice.dispose();

  const tiersDoc = JSON.parse(source('tiers.json'));
  assert.equal(tiersDoc.manifest_v1.default_model, 'sakhiya-laya');
  assert.equal(tiersDoc.manifest_v1.models[0].id, 'sakhiya-laya');
  workerLog.length = 0;
  const withdrawn = await Sakhiya.load({ model: 'sakhiya-studio-mini' });
  assert.equal(workerLog.find(m => m.type === 'init').modelUrl, 'https://huggingface.co/NikitHamal/sakhiya-laya/resolve/main/', 'the withdrawn voice must load Laya');
  withdrawn.dispose();
  const enTier = tiersDoc.tiers.find(t => t.id === 'sakhiya-laya-en');
  const enModel = tiersDoc.manifest_v1.models.find(m => m.id === 'sakhiya-laya-en');
  assert.equal(enTier.gguf_file, 'model.q8_0.gguf');
  assert.equal(enTier.mb, 4.844);
  assert.equal(enModel.size.mb, 4.844);
  assert.equal(enTier.rtf, 0.0672);
  assert.equal(enModel.latency.rtf, 0.0672);
  console.log('PASS: English G2P parity, lexicon caching, and sakhiya-laya-en manifest/CDN checks');
}

// ---- Regression tests: English Laya guard against Devanagari / empty / non-English inputs ----
{
  const devaVo = SK.vocaSymbolsEn('नमस्ते! म सखिया हुँ।');
  assert.equal(devaVo.words.length, 0, 'vocaSymbolsEn should produce zero words for Devanagari text');
  assert.equal(devaVo.hasSpeech, false, 'vocaSymbolsEn should report hasSpeech=false for Devanagari text');
  const symVo = SK.vocaSymbolsEn('+ = !!! ... ???');
  assert.equal(symVo.words.length, 0);
  assert.equal(symVo.hasSpeech, false);
  const enVo = SK.vocaSymbolsEn('Hello in 2026!');
  assert.ok(enVo.words.length > 0, 'vocaSymbolsEn should produce words for English text');
  assert.equal(enVo.hasSpeech, true);

  let encCalls = 0, decCalls = 0;
  const ttsEnv = vm.createContext({
    console, URL, Promise, Map, Set, Float32Array, BigInt, BigInt64Array, Math, performance,
    ort: {
      Tensor: class Tensor {
        constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; }
      }
    },
    SK: {
      normalizeEn: SK.normalizeEn,
      vocaSymbolsEn: SK.vocaSymbolsEn,
      splitText: t => [[[t, 0]]],
    },
    LayaSF: { synthesize() { throw new Error('synthesize must not run on non-English input'); } },
  });
  ttsEnv.window = ttsEnv;
  ttsEnv.self = ttsEnv;
  vm.runInContext(source('tts.js'), ttsEnv, { filename: 'tts.js' });

  const engine = new ttsEnv.SakhiyaWeb();
  engine.laya = true;
  engine.cfg = {
    lang: 'en',
    sample_rate: 24000,
    symbols: SK.EN76_SYMBOLS,
    phone_ids: [],
    edge_ids: [1, 2],
    vowel_ids: [],
  };
  engine.sess = {
    c_enc: { inputNames: ['tokens', 'stress'], async run() { encCalls++; throw new Error('c_enc must not run'); } },
    c_dec: { async run() { decCalls++; throw new Error('c_dec must not run'); } },
  };
  for (const badInput of ['नमस्ते! म सखिया हुँ।', 'नमस्ते म सखिया हुँ', '!!!', '   ']) {
    await assert.rejects(
      engine.say(badInput, { lang: 'en' }),
      err => err && err.code === 'NO_SPEAKABLE_ENGLISH' && /speaks English text/i.test(err.message),
      `Expected NO_SPEAKABLE_ENGLISH for input: ${JSON.stringify(badInput)}`
    );
  }
  assert.equal(encCalls, 0, 'c_enc must not be invoked when vocaSymbolsEn yields zero words');
  assert.equal(decCalls, 0, 'c_dec must not be invoked when vocaSymbolsEn yields zero words');
  console.log('PASS: English Laya guard aborts inference on Devanagari/empty inputs without running ONNX');
}

// ---- Regression tests: Studio decoupled WAV export, buffered completion, pre-start cancellation, and reset hook ----
{
  // 1. SDK Playback active/state/buffered getters and empty final chunk handling
  const sdkNodes = new Set();
  const sdkWorkerMsgs = [];
  let speakHandler = null;
  class DeferredClock {
    currentTime = 0;
    createBuffer(_, length, rate) {
      const data = new Float32Array(length);
      return {
        duration: length / rate,
        sampleRate: rate,
        copyToChannel(src) { data.set(src.subarray(0, length)); },
        getChannelData() { return data; },
      };
    }
    createBufferSource() {
      return {
        connect() {},
        start() { sdkNodes.add(this); },
        stop() {},
        disconnect() { sdkNodes.delete(this); },
      };
    }
    async close() {}
  }
  class DeferredWorker {
    postMessage(msg) {
      sdkWorkerMsgs.push(msg);
      if (msg.type === 'cancel') return;
      if (msg.type === 'init') {
        queueMicrotask(() => this.onmessage({ data: { id: msg.id, type: 'ready', info: { sampleRate: 24000, loadMs: 5 } } }));
        return;
      }
      if (msg.type === 'speak') {
        if (speakHandler) speakHandler(msg, data => this.onmessage({ data }));
      }
    }
    terminate() {}
  }
  const sdkEnv = vm.createContext({
    Worker: DeferredWorker, URL, Blob, AudioContext: DeferredClock, performance, console, document: {},
    location: new URL('https://example.org/'), setTimeout: queueMicrotask,
  });
  sdkEnv.window = sdkEnv;
  vm.runInContext(source('sakhiya.js'), sdkEnv, { filename: 'sakhiya.js' });
  const sdkVoice = await sdkEnv.Sakhiya.load();

  // Pre-start active state and pre-start stop cancellation
  const heldSpeak = [];
  speakHandler = (msg, reply) => heldSpeak.push({ msg, reply });
  const prePb = sdkVoice.play('पहिलो वाक्य। दोस्रो वाक्य।');
  assert.equal(prePb.playing, false, 'playing must be false before first chunk schedules');
  assert.equal(prePb.active, true, 'active must be true before first chunk schedules');
  assert.equal(prePb.state, 'playing');
  assert.equal(prePb.buffered, false);
  let preStarted = false, preBuffered = false;
  prePb.on('start', () => { preStarted = true; });
  prePb.on('buffered', () => { preBuffered = true; });
  await flush();
  sdkWorkerMsgs.length = 0;
  prePb.stop();
  assert.equal(prePb.active, false, 'active must be false after pre-start stop');
  assert.equal(prePb.state, 'stopped');
  assert.ok(sdkWorkerMsgs.some(m => m.type === 'cancel'), 'pre-start stop must post cancel to worker');
  for (const h of heldSpeak) h.reply({ id: h.msg.id, type: 'audio', sr: 24000, wav: Float32Array.of(0.3, 0.2), norm: 'पहिलो' });
  await flush();
  assert.equal(preStarted, false, 'cancelled pre-start playback must never emit start');
  assert.equal(preBuffered, false, 'cancelled pre-start playback must never emit buffered');

  // Final chunk trimming to zero samples still emits buffered and sets pb.buffered = true
  let emptyCallIdx = 0;
  speakHandler = (msg, reply) => {
    const idx = emptyCallIdx++;
    const wav = idx === 0 ? new Float32Array(2400).fill(0.3) : new Float32Array(0); // second chunk yields zero samples after trimSilence
    queueMicrotask(() => reply({ id: msg.id, type: 'audio', sr: 24000, wav, norm: msg.text }));
  };
  const emptyEvents = [];
  const emptyPb = sdkVoice.play('पहिलो वाक्य। दोस्रो वाक्य।');
  emptyPb.on('chunk', e => emptyEvents.push(`chunk:${e.index}`));
  emptyPb.on('buffered', e => emptyEvents.push(`buffered:${e.bufferedChunks}/${e.total}`));
  await flush();
  await flush();
  assert.equal(emptyPb.buffered, true, 'pb.buffered must become true even when final chunk trims to zero samples');
  assert.deepEqual(emptyEvents, ['chunk:0', 'buffered:1/2']);
  emptyPb.stop();
  sdkVoice.dispose();

  // 2. Full Studio DOM integration (sakhiya.js + app.js + studio.js)
  const domNodes = new Map();
  const docListeners = new Map();
  const createdUrls = [];
  const revokedUrls = [];
  let urlSeq = 0;
  const mockUrl = {
    createObjectURL(blob) {
      const u = `blob:studio-${++urlSeq}`;
      createdUrls.push({ url: u, size: blob.size });
      return u;
    },
    revokeObjectURL(u) { revokedUrls.push(u); },
  };
  const clickedDownloads = [];
  class StudioEl {
    constructor(tag = 'div', id = '') {
      this.tag = tag;
      this.id = id;
      this.className = '';
      this._innerHTML = '';
      this.textContent = '';
      this.value = '';
      this.hidden = false;
      this.disabled = false;
      this.open = false;
      this.dataset = {};
      this.children = [];
      this.attributes = {};
      this.style = { setProperty() {} };
      this._listeners = new Map();
      this.classList = {
        _set: new Set(),
        add(c) { this._set.add(c); },
        remove(c) { this._set.delete(c); },
        toggle(c, f) {
          if (f === undefined) { if (this._set.has(c)) this._set.delete(c); else this._set.add(c); }
          else if (f) this._set.add(c);
          else this._set.delete(c);
        },
        contains(c) { return this._set.has(c); },
      };
    }
    get innerHTML() { return this._innerHTML; }
    set innerHTML(v) { this._innerHTML = String(v); if (!v) this.children = []; }
    get lastElementChild() { return this.children[this.children.length - 1] || null; }
    get lastChild() { return this.children[this.children.length - 1] || this; }
    set href(v) { this.attributes.href = String(v); }
    get href() { return this.attributes.href || ''; }
    set title(v) { this.attributes.title = String(v); }
    get title() { return this.attributes.title || ''; }
    setAttribute(k, v) { this.attributes[k] = String(v); }
    getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attributes, k) ? this.attributes[k] : null; }
    removeAttribute(k) { delete this.attributes[k]; }
    appendChild(c) { this.children.push(c); return c; }
    remove() {}
    closest() { return null; }
    contains() { return false; }
    focus() {}
    querySelector(sel) {
      if (sel === '.ms') {
        if (!this._ms) this._ms = new StudioEl('span');
        return this._ms;
      }
      if (sel === 'input' || sel === 'button' || sel === 'summary' || sel === '[data-try]') {
        if (!this._child) this._child = new StudioEl(sel === 'input' ? 'input' : 'button');
        return this._child;
      }
      return null;
    }
    addEventListener(type, fn) {
      if (!this._listeners.has(type)) this._listeners.set(type, []);
      this._listeners.get(type).push(fn);
    }
    dispatchEvent(ev) {
      if (ev.type === 'input' && this.oninput) this.oninput(ev);
      for (const fn of this._listeners.get(ev.type) || []) fn(ev);
    }
    click(ev) {
      const dlName = this.download || this.attributes.download;
      if (this.tag === 'a' && dlName && this.attributes.href) {
        clickedDownloads.push({ href: this.attributes.href, download: dlName });
      }
      if (this.onclick) return this.onclick(ev || { preventDefault() {} });
    }
  }
  const getStudioEl = sel => {
    if (!domNodes.has(sel)) {
      const e = new StudioEl(sel === '#dl' ? 'a' : 'div', sel);
      if (sel === '#mdl' || sel === '#rtf') e.appendChild(new StudioEl('i'));
      if (sel === '#dl') {
        e.hidden = true;
        e.appendChild(new StudioEl('span'));
        const lbl = new StudioEl('span');
        lbl.textContent = 'Save WAV';
        e.appendChild(lbl);
      }
      if (sel === '#player' || sel === '#devaPreview' || sel === '#langNotice') e.hidden = true;
      if (sel === '#studio') e.classList.add('on');
      if (sel.startsWith('#r_')) e.value = '1';
      domNodes.set(sel, e);
    }
    return domNodes.get(sel);
  };
  const studioBody = new StudioEl('body');
  const studioNodes = new Set();
  class StudioClock {
    currentTime = 0;
    createBuffer(_, length, rate) {
      const data = new Float32Array(length);
      return {
        duration: length / rate,
        sampleRate: rate,
        copyToChannel(src) { data.set(src.subarray(0, length)); },
        getChannelData() { return data; },
      };
    }
    createBufferSource() {
      return {
        connect() {},
        start() { studioNodes.add(this); },
        stop() {},
        disconnect() { studioNodes.delete(this); },
      };
    }
    async close() {}
  }
  let studioSpeakBehavior = 'immediate';
  const heldStudioSpeaks = [];
  let heldStudioLoad = null;
  let studioDirectSpeakCalls = 0;
  let studioZeroFinalChunk = false;
  class StudioWorker {
    postMessage(msg) {
      if (msg.type === 'cancel') return;
      if (msg.type === 'init' || msg.type === 'switchModel') {
        const finish = () => this.onmessage({ data: { id: msg.id, type: 'ready', info: { sampleRate: 24000, loadMs: 25 } } });
        if (heldStudioLoad === 'hold') {
          heldStudioLoad = finish;
        } else {
          queueMicrotask(finish);
        }
        return;
      }
      if (msg.type === 'speak') {
        if (msg.group === -1) studioDirectSpeakCalls++;
        const send = () => {
          const isZero = studioZeroFinalChunk && msg.text.includes('दोस्रो');
          const wav = isZero ? new Float32Array(0) : new Float32Array(2400).fill(0.25);
          this.onmessage({ data: { id: msg.id, type: 'audio', sr: 24000, wav, norm: msg.text, ms: 10 } });
        };
        if (studioSpeakBehavior === 'hold' && msg.group > 0) {
          heldStudioSpeaks.push(send);
        } else {
          queueMicrotask(send);
        }
      }
    }
    terminate() {}
  }
  const tiersJson = source('tiers.json');
  const studioEnv = vm.createContext({
    Worker: StudioWorker,
    URL: Object.assign(function (...a) { return new URL(...a); }, mockUrl),
    Blob,
    AudioContext: StudioClock,
    performance,
    console,
    setTimeout: fn => { queueMicrotask(fn); return 1; },
    clearTimeout() {},
    requestAnimationFrame: () => 1,
    cancelAnimationFrame() {},
    Event: class Event { constructor(type) { this.type = type; } },
    location: new URL('https://example.org/'),
    document: {
      currentScript: { src: 'https://example.org/sakhiya.js?v=128' },
      body: studioBody,
      querySelector: getStudioEl,
      createElement: tag => new StudioEl(tag),
      addEventListener(type, fn) {
        if (!docListeners.has(type)) docListeners.set(type, []);
        docListeners.get(type).push(fn);
      },
    },
    fetch: async url => {
      if (String(url) === 'tiers.json') return { ok: true, json: async () => JSON.parse(tiersJson) };
      return { ok: false, status: 404, json: async () => ({}) };
    },
  });
  studioEnv.window = studioEnv;
  studioEnv.self = studioEnv;
  studioEnv.globalThis = studioEnv;
  vm.runInContext(source('sakhiya.js'), studioEnv, { filename: 'sakhiya.js' });
  vm.runInContext(source('app.js'), studioEnv, { filename: 'app.js' });
  vm.runInContext(source('studio.js'), studioEnv, { filename: 'studio.js' });
  for (let i = 0; i < 6; i++) await flush();

  const goBtn = getStudioEl('#go');
  const goLbl = getStudioEl('#golbl');
  const dlEl = getStudioEl('#dl');
  const playerEl = getStudioEl('#player');
  const playerMeta = getStudioEl('#playerMeta');
  const toggleEl = getStudioEl('#playerToggle');
  const previewEl = getStudioEl('#devaPreview');
  const textEl = getStudioEl('#text');
  const clearBtn = getStudioEl('#clearText');
  const tiersEl = getStudioEl('#tiers');
  const presetsEl = getStudioEl('#presets');

  const dispatchCtrlEnter = () => {
    const ev = { ctrlKey: true, metaKey: false, key: 'Enter', preventDefault() {} };
    for (const fn of docListeners.get('keydown') || []) fn(ev);
  };

  // AC 4a: Cancel during in-flight model download via #go click
  heldStudioLoad = 'hold';
  textEl.value = 'पहिलो वाक्य। दोस्रो वाक्य। तेस्रो वाक्य।';
  const loadClickP = goBtn.click();
  await flush();
  assert.equal(goBtn.classList.contains('busy'), true, '#go must have .busy during model download');
  await goBtn.click(); // cancel while downloading
  assert.equal(goBtn.classList.contains('busy'), false, 'clicking #go during download must clear .busy');
  assert.equal(goLbl.textContent, 'Speak', 'clicking #go during download must restore Speak label');
  heldStudioLoad(); // resolve old download silently
  await loadClickP;
  await flush();
  assert.equal(studioNodes.size, 0, 'resolved cancelled download must never start audio playback');
  assert.equal(playerEl.hidden, true);
  assert.equal(dlEl.hidden, true);

  // AC 5: Switching voice in #tiers mid-download never plays old model and keeps controls hidden
  const enTierBtn = tiersEl.children.find(c => c.dataset.id === 'sakhiya-laya-en');
  assert.ok(enTierBtn, 'Expected sakhiya-laya-en radio button');
  heldStudioLoad = 'hold';
  textEl.value = 'पहिलो वाक्य। दोस्रो वाक्य।';
  const switchClickP = goBtn.click(); // starts downloading/switching for current tier
  await flush();
  enTierBtn.click(); // switch voice mid-download
  assert.equal(goBtn.classList.contains('busy'), false, 'selectTier must clear .busy');
  assert.equal(goLbl.textContent, 'Speak', 'selectTier must reset #go to Speak');
  assert.equal(playerEl.hidden, true);
  assert.equal(dlEl.hidden, true);
  assert.equal(previewEl.hidden, true);
  if (typeof heldStudioLoad === 'function') heldStudioLoad();
  await switchClickP;
  await flush();
  assert.equal(studioNodes.size, 0, 'old model resolving after selectTier must never play');
  assert.equal(playerEl.hidden, true);
  assert.equal(dlEl.hidden, true);
  assert.equal(previewEl.hidden, true);

  // Switch back to Nepali tier for playback tests
  tiersEl.children.find(c => c.dataset.id === 'sakhiya-laya').click();
  heldStudioLoad = null;

  // AC 4b: Cancel during pre-start synthesis via Ctrl+Enter
  studioSpeakBehavior = 'hold';
  textEl.value = 'पहिलो वाक्य। दोस्रो वाक्य।';
  await goBtn.click();
  await flush();
  assert.equal(goBtn.classList.contains('busy'), true, '#go must remain .busy before first chunk plays');
  dispatchCtrlEnter();
  await flush();
  assert.equal(goBtn.classList.contains('busy'), false, 'Ctrl+Enter during pre-start synthesis must clear .busy');
  assert.equal(goLbl.textContent, 'Speak', 'Ctrl+Enter during pre-start synthesis must reset #go to Speak');
  while (heldStudioSpeaks.length) heldStudioSpeaks.shift()();
  await flush();
  assert.equal(studioNodes.size, 0, 'cancelled pre-start synthesis must never start playback');
  assert.equal(playerEl.hidden, true);

  // AC 1 & AC 2: Decoupled Save WAV mid-passage (delegates to download()), cached Blob after buffering, and Paused/Stopped meta
  studioSpeakBehavior = 'immediate';
  const threeSentenceText = 'पहिलो वाक्य यहाँ छ।\n\nदोस्रो वाक्य यहाँ छ।\n\nतेस्रो वाक्य अन्तिम खण्डको रूपमा रहनेछ।';
  assert.ok(studioEnv.Sakhiya.chunkText(threeSentenceText).length >= 3, 'Expected at least 3 chunks');
  textEl.value = threeSentenceText;
  await goBtn.click();
  for (let i = 0; i < 6; i++) await flush();
  assert.equal(playerEl.hidden, false, '#player must be visible after start');
  assert.equal(dlEl.hidden, false, '#dl must be visible immediately on start before wavReady');
  assert.equal(dlEl.getAttribute('href'), null, '#dl must not have cached blob href before all chunks buffer');
  assert.match(playerMeta.textContent, /Buffering \(2\//, 'expected buffering text while actively buffering');

  // Click #dl mid-passage -> must preventDefault and delegate to on-demand download()
  let prevented = false;
  clickedDownloads.length = 0;
  studioDirectSpeakCalls = 0;
  dlEl.click({ preventDefault() { prevented = true; } });
  for (let i = 0; i < 6; i++) await flush();
  assert.equal(prevented, true, 'clicking #dl before wavReady must preventDefault and delegate to download()');
  assert.equal(studioDirectSpeakCalls, 1, 'on-demand download() must invoke voice.speak() once');
  assert.equal(clickedDownloads.length, 1, 'on-demand download() must trigger sakhiya.wav download');
  assert.equal(clickedDownloads[0].download, 'sakhiya.wav');

  // AC 2: Pause mid-passage updates #playerMeta away from Buffering
  toggleEl.click();
  assert.match(playerMeta.textContent, /Paused/, 'pausing mid-passage must show Paused');
  assert.doesNotMatch(playerMeta.textContent, /Buffering/, 'pausing mid-passage must not show Buffering');

  // Resume and let remaining chunk buffer -> wavReady becomes true, #dl uses cached Blob without calling download()
  toggleEl.click();
  for (let i = 0; i < 4; i++) await flush();
  while (studioNodes.size) {
    const n = studioNodes.values().next().value;
    n.onended();
    for (let i = 0; i < 4; i++) await flush();
  }
  assert.ok(dlEl.getAttribute('href')?.startsWith('blob:studio-'), 'cached WAV blob URL must be set after all chunks buffer');
  assert.match(playerMeta.textContent, /Buffered for instant WAV/);
  prevented = false;
  studioDirectSpeakCalls = 0;
  dlEl.click({ preventDefault() { prevented = true; } });
  assert.equal(prevented, false, 'clicking #dl after wavReady must use native cached Blob download');
  assert.equal(studioDirectSpeakCalls, 0, 'cached Blob download must not re-run voice.speak()');

  // AC 6a: #clearText stops playback, revokes cached WAV URL, and hides #player, #dl, #devaPreview
  const cachedUrlBeforeClear = dlEl.getAttribute('href');
  clearBtn.click();
  assert.ok(revokedUrls.includes(cachedUrlBeforeClear), '#clearText must revoke cached WAV URL');
  assert.equal(playerEl.hidden, true);
  assert.equal(dlEl.hidden, true);
  assert.equal(dlEl.getAttribute('href'), null);
  assert.equal(previewEl.hidden, true);

  // AC 3: Empty final chunk still transitions wavReady to true in Studio
  studioZeroFinalChunk = true;
  textEl.value = 'पहिलो वाक्य। दोस्रो वाक्य।';
  await goBtn.click();
  for (let i = 0; i < 6; i++) await flush();
  assert.ok(dlEl.getAttribute('href')?.startsWith('blob:studio-'), 'empty final chunk must still produce cached WAV URL');
  assert.equal(dlEl.hidden, false);
  assert.match(playerMeta.textContent, /Buffered for instant WAV/);
  studioZeroFinalChunk = false;
  clearBtn.click();

  // AC 2b (Stopped status) & AC 6b (Preset load hides stale controls)
  textEl.value = threeSentenceText;
  await goBtn.click();
  for (let i = 0; i < 6; i++) await flush();
  await goBtn.click(); // stop mid-passage
  assert.match(playerMeta.textContent, /Stopped/, 'stopping mid-passage must show Stopped');
  assert.doesNotMatch(playerMeta.textContent, /Buffering/, 'stopping mid-passage must not show Buffering');
  presetsEl.children[0].click(); // load preset
  assert.equal(playerEl.hidden, true, 'loading preset must hide #player');
  assert.equal(dlEl.hidden, true, 'loading preset must hide #dl');
  assert.equal(dlEl.getAttribute('href'), null, 'loading preset must clear stale WAV href');
  assert.equal(previewEl.hidden, true, 'loading preset must hide #devaPreview');

  console.log('PASS: Studio decoupled WAV export, buffered completion, pre-start cancellation, and reset hook');
}
