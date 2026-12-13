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
