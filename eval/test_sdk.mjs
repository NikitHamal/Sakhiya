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
let response = 'audio', requests = 0;
class Worker {
  postMessage({ id, type }) {
    if (type === 'cancel') return;
    if (type === 'speak') requests++;
    if (response === 'pending') return;
    const data = type === 'init' ? { id, type: 'ready', info: { sampleRate: 24000 } }
      : { id, type: response, sr: 24000, wav: Float32Array.of(0.3, 0.2), message: 'render failed' };
    queueMicrotask(() => this.onmessage({ data }));
  }
  terminate() {}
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
response = 'pending';
const pending = voice.speak('नमस्ते।');
voice.dispose();
await assert.rejects(pending, /disposed/);
await assert.rejects(voice.speak('नमस्ते।'), /disposed/);
console.log('PASS: Nepali normalization, playback lifecycle, bounded scheduling and disposal');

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
