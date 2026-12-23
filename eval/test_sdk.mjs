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

// ---- Regression tests: English G2P normalization, punctuation spacing, irregular words, compressed lexicon, and worker lazy-load ----
{
  // 1. SK.normalizeEn parity with en_g2p.py and origin/main number/money reading
  assert.equal(SK.normalizeEn('The GPU reached 98.5% utilization at 3:30 p.m. on Dec. 21st, 2026.'),
    'The G P U reached ninety eight point five percent utilization at three thirty p m on December twenty first, twenty twenty six.');
  assert.equal(SK.normalizeEn('Dr. Smith paid $42.50 for 3rd-class tickets to London.'),
    'Doctor Smith paid forty two dollars and fifty cents for third-class tickets to London.');
  assert.equal(SK.normalizeEn('Prof. Lee checked APIs at 3:00 a.m. for €10 and £5.'),
    "Professor Lee checked A P I's at three a m for ten euros and five pounds.");
  assert.equal(SK.normalizeEn('Wait -- is Mr. Adams ready... or not?'),
    'Wait — is Mister Adams ready… or not?');

  // 2. Comma & punctuation <sp> suppression + inline fallback before async lexicon load
  assert.equal(SK.isEnLexiconLoaded(), false, 'English lexicon must not be loaded before explicit loadEnLexicon');
  const preLoad = SK.vocaSymbolsEn('Honestly, I think that sounds great.');
  const commaIdx = preLoad.sym.indexOf(',');
  assert.ok(commaIdx > 0, 'Expected comma token in vocaSymbolsEn output');
  assert.notEqual(preLoad.sym[commaIdx + 1], '<sp>', 'Comma must NOT be followed by <sp>');
  assert.equal(preLoad.sym[0], '<bos>');
  assert.equal(preLoad.sym[preLoad.sym.length - 1], '<eos>');

  // 3. Graceful fallback when lexicon fetch fails
  const failEnv = vm.createContext({
    URL, Map, Set, Uint8Array, ArrayBuffer, DecompressionStream, Response, TextDecoder, console,
    fetch: async () => ({ ok: false, status: 503 })
  });
  failEnv.window = failEnv;
  for (const file of ['g2p.js', 'voca_frontend.js']) vm.runInContext(source(file), failEnv, { filename: file });
  const failLoaded = await failEnv.SK.loadEnLexicon('https://example.org/data/en_lexicon.v1.bin.gz');
  assert.equal(failLoaded, false, 'Failed lexicon fetch must return false and retain inline fallback');
  assert.equal(failEnv.SK.isEnLexiconLoaded(), false);
  assert.ok(failEnv.SK.vocaSymbolsEn("Let's give it a try!").sym.length > 4, 'Inline fallback must still phonemize after fetch failure');

  // 4. Compressed SLX1 lexicon loading via MC.get + irregular-word & Harvard sentence verification
  const lexGz = readFileSync(new URL('../docs/data/en_lexicon.v1.bin.gz', import.meta.url));
  assert.ok(lexGz.byteLength < 1_000_000, `Compressed lexicon must be < 1.0 MB, got ${lexGz.byteLength} B`);
  let mcGetCalls = 0;
  const lexEnv = vm.createContext({
    URL, Map, Set, Uint8Array, ArrayBuffer, DecompressionStream, Response, TextDecoder, performance, console,
    MC: {
      async get(url) {
        mcGetCalls++;
        assert.match(String(url), /en_lexicon\.v1\.bin\.gz$/);
        return lexGz.buffer.slice(lexGz.byteOffset, lexGz.byteOffset + lexGz.byteLength);
      }
    }
  });
  lexEnv.window = lexEnv;
  for (const file of ['g2p.js', 'voca_frontend.js']) vm.runInContext(source(file), lexEnv, { filename: file });
  const h0 = process.memoryUsage().heapUsed;
  const t0 = performance.now();
  const ok = await lexEnv.SK.loadEnLexicon('https://example.org/data/en_lexicon.v1.bin.gz');
  const loadMs = performance.now() - t0;
  const heapDeltaMB = (process.memoryUsage().heapUsed - h0) / (1024 * 1024);
  assert.equal(ok, true);
  assert.equal(mcGetCalls, 1, 'loadEnLexicon must fetch through MC.get');
  assert.equal(lexEnv.SK.isEnLexiconLoaded(), true);
  assert.ok(loadMs < 500, `Compressed lexicon load unexpectedly slow: ${loadMs.toFixed(1)} ms`);
  assert.ok(heapDeltaMB < 20, `Compressed lexicon heap delta exceeded 20 MB: ${heapDeltaMB.toFixed(2)} MB`);

  // Irregular English words must match CMUdict-IPA + lexical stress
  const expectedIrregular = {
    colonel: [['k', 0], ['ɜː', 1], ['n', 0], ['əl', 0]],
    island: [['aɪ', 1], ['l', 0], ['ə', 0], ['n', 0], ['d', 0]],
    psychology: [['s', 0], ['aɪ', 0], ['k', 0], ['ɑː', 1], ['l', 0], ['ə', 0], ['dʒ', 0], ['i', 0]],
    castle: [['k', 0], ['æ', 1], ['s', 0], ['əl', 0]],
    Wednesday: [['w', 0], ['ɛ', 1], ['n', 0], ['z', 0], ['d', 0], ['i', 0]],
    machine: [['m', 0], ['ə', 0], ['ʃ', 0], ['iː', 1], ['n', 0]],
    photography: [['f', 0], ['ə', 0], ['t', 0], ['ɑː', 1], ['ɡ', 0], ['ɹ', 0], ['ə', 0], ['f', 0], ['i', 0]],
    listen: [['l', 0], ['ɪ', 1], ['s', 0], ['ə', 0], ['n', 0]],
  };
  for (const [w, exp] of Object.entries(expectedIrregular)) {
    const got = Array.from(lexEnv.SK.en76Word(w), pair => Array.from(pair));
    assert.deepEqual(got, exp, `Irregular word mismatch for ${w}`);
  }

  // 5. Worker lazy-loading: Nepali-only tiers must NOT load English lexicon; en & ne-en tiers MUST load it
  const lexLoads = [];
  const posted = [];
  let configLang = 'ne';
  const wEnv = vm.createContext({
    console, URL, Promise, Map, Set, Float32Array, Uint8Array, performance,
    postMessage(msg) { posted.push(msg); },
    importScripts() {
      wEnv.SK = {
        EN_LEXICON_URL: 'data/en_lexicon.v1.bin.gz',
        load() { return Promise.resolve(); },
        loadEnLexicon(url) { lexLoads.push(url); return Promise.resolve(true); },
        expand(t) { return t; },
        async normalizeAsync(t) { return t; },
      };
      wEnv.STYLES = { neutral: { pause_scale: 1, pitch_scale: 1, pitch_shift: 0, energy_scale: 1 } };
      wEnv.MC = { registerModel() {} };
      wEnv.SakhiyaGGUF = { preload() { return Promise.resolve(); } };
      wEnv.SakhiyaWeb = class {
        constructor() { this.sess = {}; this.cfg = null; this.loadMs = 1; }
        async init() { this.sess.single = { inputNames: [] }; }
      };
    },
    fetch() {
      return Promise.resolve({
        ok: true,
        async json() { return { sample_rate: 24000, params: 10, model_rev: 'r1', lang: configLang }; },
      });
    },
  });
  wEnv.self = wEnv;
  vm.runInContext(source('sakhiya-worker.js'), wEnv, { filename: 'sakhiya-worker.js' });

  // Nepali-only init -> zero English lexicon loads
  configLang = 'ne';
  wEnv.onmessage({ data: { type: 'init', id: 1, base: 'https://example.org/', ort: 'https://ort.test/', v: '1', modelUrl: 'https://example.org/models/sakhiya-laya/' } });
  await flush(); await flush();
  assert.ok(posted.some(m => m.type === 'ready' && m.id === 1));
  assert.equal(lexLoads.length, 0, 'Nepali-only model must NOT fetch English lexicon during init');

  // Switch to English model -> loads en_lexicon.v1.bin.gz
  configLang = 'en';
  wEnv.onmessage({ data: { type: 'switchModel', id: 2, modelUrl: 'https://example.org/models/sakhiya-laya-en/' } });
  await flush(); await flush();
  assert.ok(posted.some(m => m.type === 'ready' && m.id === 2));
  assert.deepEqual(lexLoads, ['https://example.org/data/en_lexicon.v1.bin.gz'], 'English model must lazy-load compressed lexicon');

  // Switch to bilingual model -> also triggers loadEnLexicon
  configLang = 'ne-en';
  wEnv.onmessage({ data: { type: 'switchModel', id: 3, modelUrl: 'https://example.org/models/sakhiya-laya-bi/' } });
  await flush(); await flush();
  assert.ok(posted.some(m => m.type === 'ready' && m.id === 3));
  assert.equal(lexLoads.length, 2, 'Bilingual ne-en model must trigger loadEnLexicon');

  console.log(`PASS: English G2P normalization, comma spacing, irregular words, compressed lexicon (${(lexGz.byteLength / 1024).toFixed(0)} KB, ${loadMs.toFixed(1)} ms, +${heapDeltaMB.toFixed(2)} MB), and worker lazy-load`);
}

// English G2P, lexicon caching, and sakhiya-laya-en manifest/CDN parity tests
{
  // 1. Lexicon loading uses window.MC.get when available (also accepts legacy plain TSV bytes)
  const mcUrls = [];
  const tsvLexEnv = vm.createContext({
    console, URL, TextDecoder, Uint8Array, ArrayBuffer,
    MC: {
      async get(u) {
        mcUrls.push(u);
        return new TextEncoder().encode("example\tɪ ɡ z ˈæ m p əl\n");
      }
    }
  });
  tsvLexEnv.window = tsvLexEnv;
  tsvLexEnv.SK = { F: { symbols: [] }, normalize: s => s, wordToPhones: () => [] };
  vm.runInContext(source('voca_frontend.js'), tsvLexEnv, { filename: 'voca_frontend.js' });
  const ok = await tsvLexEnv.SK.loadEnLexicon('https://example.org/data/en_lexicon.tsv');
  assert.equal(ok, true, 'loadEnLexicon should succeed via window.MC.get');
  assert.deepEqual(mcUrls, ['https://example.org/data/en_lexicon.tsv']);

  // 2. Load full compressed en_lexicon.v1.bin.gz and verify 0 spurious post-punctuation <sp>, abbreviations, and acronyms
  const enLexGz = readFileSync(new URL('../docs/data/en_lexicon.v1.bin.gz', import.meta.url));
  const ds = new DecompressionStream('gzip');
  const w = ds.writable.getWriter();
  w.write(enLexGz);
  w.close();
  const enLexBin = new Uint8Array(await new Response(ds.readable).arrayBuffer());
  assert.ok(SK.setEnLexicon(enLexBin) > 1_000_000, 'en_lexicon.v1.bin.gz should load >1MB SLX1 payload');

  // 2b. The packed dictionary gives the same phonemes as the .tsv, and the .tsv is read where the packed one cannot be
  {
    const enLexText = source('data/en_lexicon.tsv');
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

  // Known acronyms (including alphanumeric INT8/FP16/MP3 and plural APIs/URLs)
  const normAcro = SK.normalizeEn("Our APIs and URLs use JSON, ONNX, WASM, INT8, FP16, and MP3.");
  assert.match(normAcro, /\bA P I's\b/);
  assert.match(normAcro, /\bU R L's\b/);
  assert.match(normAcro, /\bJ S O N\b/);
  assert.match(normAcro, /\bO N N X\b/);
  assert.match(normAcro, /\bI N T eight\b/);
  assert.match(normAcro, /\bF P sixteen\b/);
  assert.match(normAcro, /\bM P three\b/);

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
  assert.equal(enTier.rtf, 0.0986);
  assert.equal(enModel.latency.rtf, 0.0986);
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
