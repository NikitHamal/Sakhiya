// voice.stream(), your own audio node in play(), and what happens to an option a voice does not follow.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { setImmediate as flush } from 'node:timers/promises';

const source = name => readFileSync(new URL('../docs/' + name, import.meta.url), 'utf8');
const sent = [], warnings = [], contexts = [], connected = [];
let held = false, fail = false;
const waiting = [];
class Worker {
  postMessage(msg) {
    structuredClone(msg);   // a real worker refuses nodes and functions
    sent.push(msg);
    if (msg.type === 'cancel') return;
    const wav = new Float32Array(2400).fill(0.5);
    const data = msg.type === 'speak'
      ? (fail ? { id: msg.id, type: 'error', message: 'render failed' } : { id: msg.id, type: 'audio', sr: 24000, wav, norm: msg.text, ms: 1 })
      : { id: msg.id, type: 'ready', info: { sampleRate: 24000, controls: /sakhiya-2\/|resolve\/pitch/.test(msg.modelUrl) } };
    const answer = () => this.onmessage({ data });
    if (held && msg.type === 'speak') waiting.push(answer); else queueMicrotask(answer);
  }
  terminate() {}
}
class Context {
  constructor() { contexts.push(this); }
  currentTime = 0; destination = { name: 'speakers' };
  createBuffer(_, length, rate) { return { duration: length / rate, copyToChannel() {} }; }
  createBufferSource() { return { connect(to) { connected.push(to); }, start() {}, stop() {}, disconnect() {} }; }
  async close() { this.closed = true; }
}
const env = vm.createContext({
  Worker, URL, Blob, AudioContext: Context, performance, document: {}, location: new URL('https://example.org/'),
  console: { ...console, warn: line => warnings.push(line) }, setTimeout: queueMicrotask,
});
env.window = env;
vm.runInContext(source('sakhiya.js'), env, { filename: 'sakhiya.js' });
const { Sakhiya } = env, spoken = () => sent.filter(m => m.type === 'speak');
const TEXT = 'पहिलो वाक्य। ' + 'यो अर्को अलि लामो वाक्य हो जसमा धेरै शब्द छन्। '.repeat(12) + '\nनयाँ अनुच्छेद।';
const plan = Sakhiya.chunkText(TEXT);
assert.ok(plan.length >= 4);

// tiers.json and the SDK name the same controls for every voice
for (const tier of JSON.parse(source('tiers.json')).tiers) {
  assert.deepEqual([...Sakhiya.models[tier.id].controls].sort(), [...tier.supported_controls].sort(), tier.id);
}

const voice = await Sakhiya.load({ model: 'sakhiya-laya' });
assert.deepEqual([...voice.controls], ['speed', 'pause', 'expression', 'energy']);

// Every piece arrives in order with its pause inside it, and only a few are made ahead of the reader.
const reader = voice.stream(TEXT, { pause: 2, speed: 1.1 });
await flush(); await flush();
assert.equal(spoken().length, 2, 'two pieces wait for the reader, no more');
assert.deepEqual({ ...spoken()[0].opts }, { pause: 2, speed: 1.1 });
const got = [];
for await (const piece of reader) got.push(piece);
assert.deepEqual(got.map(p => p.index), got.map((_, i) => i));
assert.equal(got.length, plan.length);
assert.deepEqual(got.map(p => p.text), Array.from(plan, c => c.text));
assert.ok(got.every(p => p.samples.constructor.name === 'Float32Array' && p.sampleRate === 24000 && p.total === plan.length));
assert.ok(Math.abs(got[0].pause - 0.4) < 1e-6, 'a pause of 0.2 s, doubled');
assert.equal(got.at(-1).pause, 0);
assert.equal(got[0].samples.length, 2400 + 9600);
assert.equal(got[0].samples.at(-1), 0);
assert.equal(contexts.length, 0, 'streaming opens no audio device');

// Leaving the loop, cancel() and a newer utterance all stop the worker; the loop then ends without an error.
for (const leave of [
  async s => { for await (const _ of s) break; },
  async s => { await s.next(); s.cancel(); },
  async s => { await s.next(); voice.cancel(); },
  async s => { await s.next(); voice.stream('अर्को।'); },
  async s => { await s.next(); voice.play('अर्को।').cancel(); },
]) {
  const s = voice.stream(TEXT);
  await leave(s);
  assert.equal((await s.next()).done, true);
  assert.ok(sent.some(m => m.type === 'cancel'), 'the worker is told');
  sent.length = 0;
}
// A reader that waits for a piece is let go too.
held = true;
const stuck = voice.stream(TEXT), next = stuck.next();
stuck.cancel();
assert.equal((await next).done, true);
held = false;
for (const answer of waiting.splice(0)) answer();
assert.equal((await voice.stream('  ').next()).done, true, 'nothing to say');

fail = true;
await assert.rejects(voice.stream(TEXT).next(), /render failed/);
fail = false;

// Play through a node of yours: its context is used, no other is opened, and dispose() leaves it alone.
const mine = new Context(), node = { context: mine }, opened = contexts.length;
sent.length = connected.length = 0;
const pb = voice.play('नमस्ते।', { destination: node });
await flush(); await flush();
assert.equal(connected[0], node);
assert.equal(contexts.length, opened);
assert.deepEqual(Object.keys(spoken()[0].opts), [], 'the node stays on the page');
pb.cancel();
const own = voice.play('नमस्ते।', { context: mine });
await flush(); await flush();
assert.equal(connected.at(-1), mine.destination);
own.cancel();

// An option this voice does nothing with: said once in the console, listed on the result, not sent.
sent.length = 0;
const result = await voice.speak('नमस्ते।', { pitch: 0.12, emotion: 'joy', expression: 1.2 });
assert.deepEqual([...result.ignored], ['pitch', 'emotion']);
assert.deepEqual({ ...sent[0].opts }, { expression: 1.2 });
assert.deepEqual([...voice.stream('नमस्ते।', { pitch: 0.12 }).ignored], ['pitch']);
const silent = voice.play('नमस्ते।', { pitch: 0 });
assert.deepEqual([...silent.ignored], [], 'a neutral value asks for nothing');
silent.cancel();
assert.equal(warnings.length, 2);
assert.match(warnings[0], /"pitch" has no effect on sakhiya-laya\. Voices that use it: sakhiya-2\./);
assert.match(warnings[1], /"emotion".*not a speech option/);

await voice.switchModel('sakhiya-2');
assert.ok(voice.controls.includes('pitch'));
assert.deepEqual([...(await voice.speak('नमस्ते।', { pitch: 0.12 })).ignored], []);
assert.equal(sent.at(-1).opts.pitch, 0.12);
voice.dispose();
assert.equal(mine.closed, undefined);
assert.throws(() => voice.stream('क'), /disposed/);
const elsewhere = await Sakhiya.load({ model: 'sakhiya-2', modelUrl: 'https://example.com/resolve/pitch/' });
assert.ok(elsewhere.controls.includes('pitch'), 'a folder of your own is asked, not guessed');

console.log('PASS: streaming, custom audio output and ignored options.');
