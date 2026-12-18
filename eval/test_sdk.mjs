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
for (const file of ['g2p.js', 'sakhiya.js']) vm.runInContext(source(file), env, { filename: file });
const { SK, Sakhiya } = env;
await SK.load();
for (const input of ['-५°C', '−5°C']) assert.equal(SK.expand(input), 'माइनस पाँच डिग्री सेल्सियस');
assert.equal(SK.expand('५ mg'), 'पाँच मिलिग्राम');
assert.equal(SK.expand('2.5mL'), 'दुई दशमलव पाँच मिलिलिटर');
assert.equal(SK.expand('१०:३० बजे।'), 'दश बजेर तिस मिनेट।');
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
assert.ok(workerLog.some(m => m.type === 'switchModel' && m.modelUrl === 'https://example.org/models/micro-am2/'));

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
          this.sess.single = { inputNames: ['dur_mult'] };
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

  // 1. Cold init: 1 variadic importScripts call with 8 scripts, and concurrent frontend/config/preload start.
  resolveConfig = 'wait';
  workerEnv.onmessage({ data: { type: 'init', id: 1, base: 'https://example.org/', ort: 'https://ort.test/', v: '95', modelUrl: 'https://example.org/models/v2b/' } });
  await flush();
  assert.equal(importCalls.length, 1, 'Expected a single variadic importScripts call');
  assert.equal(importCalls[0].length, 8, 'Expected all 8 worker scripts in one importScripts call');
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

  // 2. Serialize switchModel behind in-flight speak; no script/frontend/preload reloads; normalizeAsync wrapper not stacked.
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

console.log('PASS: Nepali normalization, playback lifecycle, bounded scheduling, switchModel, parallel worker init, and disposal');
