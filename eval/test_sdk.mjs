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
assert.ok(
  workerLog.some(m => m.type === 'switchModel' && m.modelUrl === 'https://huggingface.co/NikitHamal/sakhiya-2-lite/resolve/main/' && m.fallbackModelUrl === 'https://example.org/models/micro-am2/' && m.expectedBytes === Sakhiya.models['micro-am2'].bytes),
  'switchModel should resolve default HF Hub URL, local fallbackModelUrl, and expectedBytes for micro-am2'
);
assert.equal(Sakhiya.resolveModelUrl('sakhiya-laya', 'https://example.org/'), 'https://huggingface.co/NikitHamal/sakhiya-laya/resolve/main/');
assert.equal(Sakhiya.resolveModelUrl('sakhiya-laya-en', 'https://example.org/'), 'https://huggingface.co/NikitHamal/sakhiya-laya-en/resolve/main/');
assert.equal(Sakhiya.resolveModelUrl('unlisted-local-model', 'https://example.org/'), 'https://example.org/models/unlisted-local-model/');

workerLog.length = 0;
await voice.switchModel({ model: 'sakhiya-laya-en' });
assert.ok(
  workerLog.some(m => m.type === 'switchModel' && m.modelUrl === 'https://huggingface.co/NikitHamal/sakhiya-laya-en/resolve/main/' && m.fallbackModelUrl === 'https://example.org/models/sakhiya-laya-en/' && m.expectedBytes === Sakhiya.models['sakhiya-laya-en'].bytes),
  'switchModel should resolve HF Hub primary URL, local fallback, and expectedBytes for sakhiya-laya-en'
);

workerLog.length = 0;
await voice.switchModel({ model: 'sakhiya-laya', modelUrl: '/custom-models/my-laya/' });
assert.ok(
  workerLog.some(m => m.type === 'switchModel' && m.modelUrl === 'https://example.org/custom-models/my-laya/' && m.fallbackModelUrl === null && m.expectedBytes === 0),
  'switchModel must preserve custom modelUrl overrides'
);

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
            async json() { return { sample_rate: 24000, params: 42, model_rev: 'r1' }; },
          });
        });
      }
      return Promise.resolve({
        ok: true,
        async json() { return { sample_rate: 24000, params: 42, model_rev: 'r1' }; },
      });
    },
  });
  workerEnv.self = workerEnv;
  vm.runInContext(source('sakhiya-worker.js'), workerEnv, { filename: 'sakhiya-worker.js' });

  // 1. Cold init: 1 variadic importScripts call with 9 scripts, and concurrent frontend/config/preload start.
  resolveConfig = 'wait';
  workerEnv.onmessage({ data: { type: 'init', id: 1, base: 'https://example.org/', ort: 'https://ort.test/', v: '107', modelUrl: 'https://example.org/models/v2b/' } });
  await flush();
  assert.equal(importCalls.length, 1, 'Expected a single variadic importScripts call');
  assert.equal(importCalls[0].length, 9, 'Expected all 9 worker scripts in one importScripts call');
  assert.ok(timeline.includes('frontend:https://example.org/data/frontend.json'), 'Expected frontend.json load to start before config resolves');
  assert.ok(timeline.includes('fetch:https://example.org/models/v2b/config.json'), 'Expected config.json fetch to start concurrently with frontend.json');
  assert.ok(timeline.includes('preload:https://example.org/wasm/'), 'Expected WASM preload to start concurrently with frontend.json and config.json');
  assert.ok(!posted.some(m => m.type === 'ready'), 'Worker must not post ready until all three concurrent tasks finish');

  resolveFrontend();
  resolveConfig();
  await flush();
  await flush();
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

// ---- Regression tests: unified URL resolution, MC.cachedBytes matchers, multi-part progress aggregation, and Studio app.js ----
{
  const tiersData = JSON.parse(source('tiers.json'));
  const tiers = tiersData.tiers;

  // 1. MC.cachedBytes supports string prefix, array of prefixes, and predicate function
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
    },
    async delete(name) { buckets.delete(name); }
  };
  class CacheResp {
    constructor(buf, init = {}) {
      this._buf = buf;
      this.headers = { get: k => (init.headers || {})[k.toLowerCase()] || null };
    }
    async arrayBuffer() { return this._buf; }
    clone() { return this; }
    async blob() { return { size: this._buf.byteLength }; }
  }
  const cacheStore = await mockCaches.open('sakhiya-models-v2');
  const seededFiles = [
    ['https://huggingface.co/NikitHamal/sakhiya-studio-mini/resolve/main/mini_backbone.int8.onnx?rev=1', 5000000],
    ['https://huggingface.co/NikitHamal/sakhiya-studio-mini/resolve/main/mini_cfm_4step.fp16.onnx?rev=1', 4410921],
    ['https://huggingface.co/NikitHamal/sakhiya-studio-mini/resolve/main/mini_vocos.fp16.onnx?rev=1', 4000000],
    ['https://huggingface.co/NikitHamal/sakhiya-laya/resolve/main/laya_enc.int8.onnx?rev=1', 2000000],
    ['https://huggingface.co/NikitHamal/sakhiya-laya/resolve/main/laya_dec.int8.onnx?rev=1', 3096502],
    ['https://example.org/models/sakhiya-laya-en/laya_enc.int8.onnx?rev=1', 2039087],
    ['https://example.org/models/sakhiya-laya-en/laya_dec.int8.onnx?rev=1', 3144598],
    ['https://huggingface.co/NikitHamal/sakhiya-2/resolve/main/model.q8_0.gguf?r=1', 10517568],
    ['https://huggingface.co/NikitHamal/sakhiya-2-lite/resolve/main/laya_enc.int8.onnx?rev=1', 1100076],
    ['https://huggingface.co/NikitHamal/sakhiya-2-nano/resolve/main/laya_enc.int8.onnx?rev=1', 236856],
    ['https://huggingface.co/NikitHamal/sakhiya-2-femto/resolve/main/laya_enc.int8.onnx?rev=1', 56647],
  ];
  for (const [u, sz] of seededFiles) {
    await cacheStore.put(u, new CacheResp(new ArrayBuffer(sz), { headers: { 'content-length': String(sz) } }));
  }

  const mcEnv = vm.createContext({
    URL, Map, Uint8Array, ArrayBuffer, console,
    location: new URL('https://example.org/'),
    navigator: {},
    caches: mockCaches,
    Response: CacheResp,
  });
  mcEnv.window = mcEnv;
  vm.runInContext(source('modelcache.js'), mcEnv, { filename: 'modelcache.js' });
  assert.equal(await mcEnv.MC.cachedBytes('/models/sakhiya-laya-en/'), 5183685, 'string prefix matcher must remain compatible');
  assert.equal(
    await mcEnv.MC.cachedBytes(['https://huggingface.co/NikitHamal/sakhiya-studio-mini/resolve/main/', '/models/sakhiya-studio-mini/']),
    13410921,
    'array prefix matcher must sum matching HF Hub URLs'
  );
  assert.equal(
    await mcEnv.MC.cachedBytes(url => url.includes('/sakhiya-laya/')),
    5096502,
    'predicate matcher must filter by URL'
  );

  // 2. Multi-part progress aggregation in SakhiyaWeb.init (studio_flow 3-part & laya_sf 2-part: cold, warm, partial)
  const makeChunkedResp = (sizes, withContentLength = true) => {
    const total = sizes.reduce((a, b) => a + b, 0);
    const chunks = sizes.map(s => new Uint8Array(s).fill(1));
    return {
      ok: true,
      status: 200,
      headers: { get: k => (k.toLowerCase() === 'content-length' && withContentLength ? String(total) : 'application/octet-stream') },
      body: {
        getReader() {
          let i = 0;
          return {
            async read() {
              if (i >= chunks.length) return { done: true, value: undefined };
              return { done: false, value: chunks[i++] };
            }
          };
        }
      },
      async arrayBuffer() { return new ArrayBuffer(total); }
    };
  };

  async function runMultiPartScenario(cfg, partSizes, cachedSet, expectedTotal) {
    const events = [];
    let sessionCreates = 0;
    const ttsEnv = vm.createContext({
      URL, Map, Set, Uint8Array, Uint32Array, Float32Array, Float64Array, Int32Array, ArrayBuffer, BigInt, BigInt64Array,
      Math, console, performance, location: new URL('https://example.org/'),
      ort: {
        env: { wasm: { wasmPaths: '', numThreads: 1 } },
        InferenceSession: { async create() { sessionCreates++; return { inputNames: [] }; } }
      },
      MC: {
        async get(url, _warm, onProgress) {
          const fname = Object.keys(partSizes).find(k => url.includes(k));
          const chunks = partSizes[fname];
          const total = chunks.reduce((a, b) => a + b, 0);
          if (cachedSet.has(fname)) {
            if (onProgress) onProgress({ loaded: total, total, cached: true, url });
            return new ArrayBuffer(total);
          }
          let loaded = 0;
          if (onProgress) onProgress({ loaded: 0, total, cached: false, url });
          for (const sz of chunks) {
            loaded += sz;
            if (onProgress) onProgress({ loaded, total, cached: false, url });
          }
          return new ArrayBuffer(total);
        }
      },
      fetch: async url => {
        if (url.endsWith('config.json')) return { ok: true, async json() { return cfg; } };
        const fname = Object.keys(partSizes).find(k => url.includes(k));
        return makeChunkedResp(partSizes[fname]);
      }
    });
    ttsEnv.window = ttsEnv;
    ttsEnv.self = ttsEnv;
    vm.runInContext(source('tts.js'), ttsEnv, { filename: 'tts.js' });
    const engine = new ttsEnv.SakhiyaWeb();
    await engine.init('tiny', 'https://huggingface.co/NikitHamal/test/resolve/main/', p => events.push({ ...p }), expectedTotal);
    return { events, sessionCreates };
  }

  // studio_flow (3 parts) cold download
  const studioCold = await runMultiPartScenario(
    { studio_flow: true, model_rev: 'r1', sample_rate: 24000 },
    { 'mini_backbone.int8.onnx': [2000, 3000], 'mini_cfm_4step.fp16.onnx': [1500, 2500], 'mini_vocos.fp16.onnx': [1000, 2000] },
    new Set(),
    12000
  );
  assert.equal(studioCold.sessionCreates, 3);
  const coldDownloads = studioCold.events.filter(e => e.phase === 'downloading');
  const coldInits = studioCold.events.filter(e => e.phase === 'initializing');
  assert.ok(coldDownloads.length >= 6, 'Expected streaming download events across all 3 parts');
  assert.equal(coldInits.length, 1, 'Expected exactly one initializing event after all 3 parts finish');
  for (let i = 1; i < studioCold.events.length; i++) {
    assert.ok(studioCold.events[i].loaded >= studioCold.events[i - 1].loaded, 'Aggregate loaded bytes must be strictly non-decreasing');
  }
  assert.equal(coldInits[0].loaded, 12000);
  assert.equal(coldInits[0].total, 12000);
  assert.equal(coldInits[0].cached, false);
  assert.equal(coldInits[0].part, 3);
  assert.equal(coldInits[0].parts, 3);

  // studio_flow (3 parts) warm cache
  const studioWarm = await runMultiPartScenario(
    { studio_flow: true, model_rev: 'r1', sample_rate: 24000 },
    { 'mini_backbone.int8.onnx': [5000], 'mini_cfm_4step.fp16.onnx': [4000], 'mini_vocos.fp16.onnx': [3000] },
    new Set(['mini_backbone.int8.onnx', 'mini_cfm_4step.fp16.onnx', 'mini_vocos.fp16.onnx']),
    12000
  );
  assert.equal(studioWarm.events.filter(e => e.phase === 'downloading').length, 0, 'Warm cache load must not emit downloading events');
  assert.equal(studioWarm.events.length, 1);
  assert.deepEqual(studioWarm.events[0], { loaded: 12000, total: 12000, cached: true, part: 3, parts: 3, phase: 'initializing' });

  // laya_sf (2 parts) partial cache (part 1 cached, part 2 downloaded)
  const layaPartial = await runMultiPartScenario(
    { laya_sf: true, model_rev: 'r1', sample_rate: 24000 },
    { 'laya_enc.int8.onnx': [2000], 'laya_dec.int8.onnx': [1000, 2000] },
    new Set(['laya_enc.int8.onnx']),
    5000
  );
  const partialDownloads = layaPartial.events.filter(e => e.phase === 'downloading');
  assert.ok(partialDownloads.length >= 2);
  assert.equal(partialDownloads[0].loaded, 2000, 'Partial cache download must start from cached part byte offset');
  assert.equal(partialDownloads[0].part, 2);
  assert.equal(partialDownloads[0].parts, 2);
  const partialInits = layaPartial.events.filter(e => e.phase === 'initializing');
  assert.equal(partialInits.length, 1);
  assert.equal(partialInits[0].cached, false);
  assert.equal(partialInits[0].loaded, 5000);

  // 3. Studio app.js: tierForUrl, renderStorage(), getVoice(), and onStatus()
  const domElements = new Map();
  function makeEl(tag, cls = '', html = '') {
    const node = {
      tag, className: cls, _innerHTML: html, textContent: '', hidden: false,
      value: '', dataset: {}, children: [], attrs: {},
      get innerHTML() { return this._innerHTML; },
      set innerHTML(v) { this._innerHTML = v; this.children.length = 0; },
      classList: { toggle() {}, contains() { return false; } },
      setAttribute(k, v) { this.attrs[k] = v; },
      addEventListener() {},
      dispatchEvent() {},
      appendChild(c) { this.children.push(c); return c; },
      querySelector(sel) {
        if (sel === 'button') return { onclick: null };
        if (sel === '[data-try]') return { onclick: null };
        if (sel === 'input') return { oninput: null };
        return makeEl('span');
      },
      get lastElementChild() {
        if (!this._child) this._child = { textContent: '' };
        return this._child;
      },
      contains() { return false; }
    };
    return node;
  }
  for (const id of ['#storage', '#storageTotal', '#tiers', '#modelList', '#text', '#count', '#presets', '#clearText', '#primarySliders', '#sliders', '#reset', '#go', '#golbl', '#dl', '#clearModels', '#mdl', '#rtf', '#msg']) {
    domElements.set(id, makeEl('div'));
  }
  domElements.set('.examples', makeEl('details'));
  domElements.set('#go .ms', makeEl('span'));

  const statusHistory = [];
  const origMdl = domElements.get('#mdl');
  const mdlChild = {
    _t: '',
    get textContent() { return this._t; },
    set textContent(v) { this._t = v; statusHistory.push({ mdl: v, golbl: domElements.get('#golbl').textContent }); }
  };
  Object.defineProperty(origMdl, 'lastElementChild', { get: () => mdlChild });

  let capturedOnStatus = null;
  const appEnv = vm.createContext({
    URL, Map, Set, Promise, console, performance,
    Event: class Event { constructor(t) { this.type = t; } },
    location: new URL('https://example.org/'),
    document: {
      querySelector: s => {
        if (s.startsWith('#r_') || s.startsWith('#v_')) {
          if (!domElements.has(s)) domElements.set(s, makeEl('input'));
        }
        return domElements.get(s) || null;
      },
      createElement: t => makeEl(t),
      addEventListener() {},
    },
    MC: mcEnv.MC,
    Sakhiya: {
      resolveModelUrl: Sakhiya.resolveModelUrl,
      warm() {},
      load(opts) {
        capturedOnStatus = opts.onStatus;
        return Promise.resolve({
          _disposed: false,
          info: { loadMs: 250 },
          switchModel(o) { capturedOnStatus = o.onStatus; return Promise.resolve(this); }
        });
      }
    },
    fetch: async () => ({ json: async () => tiersData }),
  });
  appEnv.window = appEnv;
  vm.runInContext(source('app.js'), appEnv, { filename: 'app.js' });
  await flush();
  await flush();

  // Verify tierForUrl matches all 6 HF Hub Nepali models and local sakhiya-laya-en + self-hosted local URLs
  const tierForUrl = vm.runInContext('tierForUrl', appEnv);
  for (const t of tiers) {
    const hfOrDefault = Sakhiya.resolveModelUrl(t.id, 'https://example.org/') + 'weight.onnx';
    const localSelfHosted = 'https://selfhosted.test/' + t.dir + 'weight.onnx';
    assert.equal(tierForUrl(hfOrDefault)?.id, t.id, `tierForUrl must match resolved URL for ${t.id}`);
    assert.equal(tierForUrl(localSelfHosted)?.id, t.id, `tierForUrl must match local URL for ${t.id}`);
  }

  // Verify sakhiya-worker.js forwards phase, part, parts, and expectedBytes
  {
    const wPosted = [];
    let receivedExpected = null;
    const wEnv = vm.createContext({
      console, URL, Promise, Map, Set, Float32Array, Uint8Array,
      performance: { now: () => 1000 },
      postMessage(msg) { wPosted.push(msg); },
      importScripts() {
        wEnv.SK = { load: () => Promise.resolve(), expand: t => t, async normalizeAsync(t) { return t; } };
        wEnv.STYLES = { neutral: { pause_scale: 1, pitch_scale: 1, pitch_shift: 0, energy_scale: 1 } };
        wEnv.MC = { registerModel() {} };
        wEnv.SakhiyaWeb = class {
          constructor() { this.sess = {}; this.cfg = null; this.loadMs = 10; }
          async init(_v, _u, onProgress, expectedTotal) {
            receivedExpected = expectedTotal;
            onProgress({ loaded: 1000, total: expectedTotal, cached: false, part: 1, parts: 3, phase: 'downloading' });
            onProgress({ loaded: 5000, total: expectedTotal, cached: false, part: 2, parts: 3, phase: 'downloading' });
            onProgress({ loaded: expectedTotal, total: expectedTotal, cached: false, part: 3, parts: 3, phase: 'initializing' });
          }
        };
      },
      fetch: async () => ({ ok: true, async json() { return { sample_rate: 24000, params: 100, model_rev: 'r1' }; } }),
    });
    wEnv.self = wEnv;
    vm.runInContext(source('sakhiya-worker.js'), wEnv, { filename: 'sakhiya-worker.js' });
    wEnv.onmessage({
      data: {
        type: 'init', id: 10, base: 'https://example.org/', ort: 'https://ort.test/', v: '114',
        modelUrl: 'https://huggingface.co/NikitHamal/sakhiya-studio-mini/resolve/main/',
        expectedBytes: 13410921
      }
    });
    await flush();
    await flush();
    assert.equal(receivedExpected, 13410921, 'Worker must pass expectedBytes into SakhiyaWeb.init');
    const modelStatuses = wPosted.filter(m => m.type === 'status' && m.stage === 'model');
    assert.ok(modelStatuses.some(m => m.phase === 'downloading' && m.part === 1 && m.parts === 3 && m.total === 13410921));
    assert.ok(modelStatuses.some(m => m.phase === 'initializing' && m.part === 3 && m.parts === 3 && m.loaded === 13410921));
  }

  // Verify renderStorage() has 7 labeled rows and 0 "Other files"
  await appEnv.renderStorage();
  const storageRows = domElements.get('#storage').children;
  assert.equal(storageRows.length, 7, 'Expected 7 labeled model rows in Device Storage');
  assert.ok(storageRows.every(r => !r.innerHTML.includes('Other files')), 'Zero cached Nepali models should appear under Other files');

  // Verify warm reload in getVoice() shows "loading from this device…" and "Loading model…"
  statusHistory.length = 0;
  await appEnv.getVoice();
  assert.ok(statusHistory.some(s => s.mdl.includes('loading from this device')), 'Warm reload must show loading from this device');
  assert.equal(domElements.get('#golbl').textContent, 'Loading model…', 'Warm reload must set #golbl to Loading model…');

  // Verify onStatus handles multi-part downloading monotonically and switches to initializing once
  statusHistory.length = 0;
  domElements.get('#golbl').textContent = 'Downloading model…';
  capturedOnStatus('model', { loaded: 2000000, total: 13410921, cached: false, part: 1, parts: 3, phase: 'downloading' });
  assert.equal(mdlChild.textContent, 'Sakhiya Studio Mini · 2.0 MB / 13.4 MB');
  assert.equal(domElements.get('#golbl').textContent, 'Downloading model…');
  capturedOnStatus('model', { loaded: 8000000, total: 13410921, cached: false, part: 2, parts: 3, phase: 'downloading' });
  assert.equal(mdlChild.textContent, 'Sakhiya Studio Mini · 8.0 MB / 13.4 MB');
  assert.equal(domElements.get('#golbl').textContent, 'Downloading model…');
  capturedOnStatus('model', { loaded: 13410921, total: 13410921, cached: false, part: 3, parts: 3, phase: 'downloading' });
  assert.equal(mdlChild.textContent, 'Sakhiya Studio Mini · 13.4 MB / 13.4 MB');
  assert.equal(domElements.get('#golbl').textContent, 'Downloading model…');
  capturedOnStatus('model', { loaded: 13410921, total: 13410921, cached: false, part: 3, parts: 3, phase: 'initializing' });
  assert.equal(mdlChild.textContent, 'Sakhiya Studio Mini · initializing…');
  assert.equal(domElements.get('#golbl').textContent, 'Loading model…');
  assert.equal(statusHistory.filter(s => s.mdl.includes('initializing')).length, 1, 'Expected exactly one initializing transition');

  console.log('PASS: unified URL resolution, MC.cachedBytes matchers, multi-part progress aggregation, and Studio storage/status');
}
