// Verify parity across docs/sakhiya.js, index.mjs, index.d.ts, package.json, INTEGRATION.md, and docs/integrate.html.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { setImmediate as flush } from 'node:timers/promises';

const rootFile = rel => readFileSync(new URL('../' + rel, import.meta.url), 'utf8');

const pkg = JSON.parse(rootFile('package.json'));
const dts = rootFile('index.d.ts');
const md = rootFile('INTEGRATION.md');
const readme = rootFile('README.md');
const html = rootFile('docs/integrate.html');
const tiersDoc = JSON.parse(rootFile('docs/tiers.json'));
const compareManifest = JSON.parse(rootFile('docs/compare/manifest.json'));
const comparePeaks = JSON.parse(rootFile('docs/compare/peaks.json'));
const sakhiyaSrc = rootFile('docs/sakhiya.js');

// 1. Validate package.json public npm configuration and tarball allowlist
assert.notEqual(pkg.private, true, 'package.json must not be marked private');
assert.equal(pkg.types, './index.d.ts', 'package.json must declare types: ./index.d.ts');
assert.equal(pkg.main, './index.mjs', 'package.json must declare main: ./index.mjs');
assert.ok(pkg.exports && pkg.exports['.'], 'package.json must define exports["."]');
assert.equal(pkg.exports['.'].types, './index.d.ts');
assert.equal(pkg.exports['.'].import, './index.mjs');
assert.ok(Array.isArray(pkg.files), 'package.json must define a files allowlist');
for (const requiredFile of ['index.mjs', 'index.d.ts', 'docs/sakhiya.js', 'README.md', 'LICENSE', 'LICENSE-MODELS.md']) {
  assert.ok(pkg.files.includes(requiredFile), `package.json files allowlist must include ${requiredFile}`);
}
for (const entry of pkg.files) {
  assert.doesNotMatch(entry, /(^docs\/models|\.onnx$|\.gguf$|\.wasm$)/i, `package.json files must not bundle model/WASM weights: ${entry}`);
}

// 2. Dynamically introspect docs/sakhiya.js public API surface
class MockClock {
  currentTime = 0;
  createBuffer(_, length, rate) { return { duration: length / rate, copyToChannel() {} }; }
  createBufferSource() { return { connect() {}, start() {}, stop() {}, disconnect() {} }; }
  async close() {}
}

class MockWorker {
  postMessage(msg) {
    if (msg.type === 'cancel') return;
    if (msg.type === 'init') {
      queueMicrotask(() => this.onmessage({ data: { id: msg.id, type: 'ready', info: { sampleRate: 24000 } } }));
      return;
    }
    if (msg.type === 'speak') {
      queueMicrotask(() => this.onmessage({ data: { id: msg.id, type: 'audio', sr: 24000, wav: Float32Array.of(0.2, 0.1), norm: msg.text, ms: 5 } }));
    }
  }
  terminate() {}
}

const env = vm.createContext({
  Worker: MockWorker,
  URL,
  Blob,
  AudioContext: MockClock,
  performance,
  console,
  document: {},
  location: new URL('https://example.org/'),
  setTimeout: queueMicrotask,
});
env.window = env;
vm.runInContext(sakhiyaSrc, env, { filename: 'docs/sakhiya.js' });

const sdkKeys = Object.keys(env.Sakhiya).filter(k => !k.startsWith('_'));
const voice = await env.Sakhiya.load();
const voiceMethods = Object.getOwnPropertyNames(Object.getPrototypeOf(voice))
  .filter(k => k !== 'constructor' && !k.startsWith('_'));

const stateEvents = [];
const pb = voice.play('नमस्ते।');
pb.on('state', s => stateEvents.push(s));
await flush();
const playbackKeys = Object.getOwnPropertyNames(pb).filter(k => !k.startsWith('_'));
pb.stop();
await pb.done;
voice.dispose();

assert.ok(stateEvents.length > 0, 'Playback must emit state events');
const statePayloadKeys = Object.keys(stateEvents[0]);

const allModelIds = Object.keys(env.Sakhiya.models);
const aliasIds = new Set(['v2b', 'micro-am2', 'nano', 'femto']);
const canonicalModelIds = allModelIds.filter(id => !aliasIds.has(id));
assert.equal(canonicalModelIds.length, 9, `Expected 9 canonical models in docs/sakhiya.js, found ${canonicalModelIds.length}`);

// Helper to extract a TypeScript interface block from index.d.ts
function interfaceBody(source, name) {
  const re = new RegExp(`export interface ${name}\\s*\\{([\\s\\S]*?)\\n\\}`, 'm');
  const m = source.match(re);
  assert.ok(m, `index.d.ts must export interface ${name}`);
  return m[1];
}

// 3. Verify index.d.ts covers every public runtime symbol, type, and model
const sdkBody = interfaceBody(dts, 'SakhiyaSDK');
for (const key of sdkKeys) {
  assert.match(sdkBody, new RegExp(`\\b${key}\\b`), `index.d.ts SakhiyaSDK is missing public member "${key}"`);
}

const voiceBody = interfaceBody(dts, 'Voice');
for (const method of voiceMethods) {
  assert.match(voiceBody, new RegExp(`\\b${method}\\s*\\(`), `index.d.ts Voice is missing public method "${method}()"`);
}

const playbackBody = interfaceBody(dts, 'Playback');
for (const key of playbackKeys) {
  assert.match(playbackBody, new RegExp(`\\b${key}\\b`), `index.d.ts Playback is missing public member "${key}"`);
}

const stateBody = interfaceBody(dts, 'PlaybackState');
for (const key of statePayloadKeys) {
  assert.match(stateBody, new RegExp(`\\b${key}\\b`), `index.d.ts PlaybackState is missing field "${key}"`);
}

for (const requiredType of ['ModelId', 'LoadOptions', 'SpeechOptions', 'PlaybackState', 'Voice', 'Playback', 'Sakhiya']) {
  assert.match(dts, new RegExp(`\\b${requiredType}\\b`), `index.d.ts must declare ${requiredType}`);
}
assert.match(dts, /"ne"\s*\|\s*"en"\s*\|\s*"auto"\s*\|\s*"ne-en"/, 'index.d.ts must type SpeechOptions.lang as "ne" | "en" | "auto" | "ne-en"');

for (const id of allModelIds) {
  assert.ok(dts.includes(`"${id}"`), `index.d.ts must include model id "${id}"`);
}

// 4. Verify INTEGRATION.md and docs/integrate.html parity with docs/sakhiya.js
function checkDocs(docText, docName) {
  for (const method of voiceMethods) {
    assert.match(docText, new RegExp(`\\b${method}\\s*\\(`), `${docName} must document Voice.${method}()`);
  }
  for (const key of playbackKeys) {
    const isMethod = typeof pb[key] === 'function';
    const re = isMethod ? new RegExp(`\\b${key}\\s*\\(`) : new RegExp(`\\b${key}\\b`);
    assert.match(docText, re, `${docName} must document Playback.${key}`);
  }
  assert.match(docText, /`state`|<code>state<\/code>/, `${docName} must document the Playback "state" event`);
  assert.match(docText, /npm install github:NikitHamal\/Sakhiya/, `${docName} must document the npm install quickstart`);
  assert.match(docText, /"en"|&quot;en&quot;/, `${docName} must document lang: "en"`);
  assert.match(docText, /"ne-en"|&quot;ne-en&quot;/, `${docName} must document lang: "ne-en"`);
  for (const id of canonicalModelIds) {
    assert.ok(docText.includes(id), `${docName} must document canonical model "${id}"`);
  }
  assert.doesNotMatch(docText, /nepali only\./i, `${docName} must not contain stale "Nepali only." claim`);
  assert.doesNotMatch(docText, /one voice\./i, `${docName} must not contain stale "One voice." claim`);
  assert.doesNotMatch(docText, /\bseven shipped (models|voices)\b/i, `${docName} must not contain stale seven-model copy`);
  assert.doesNotMatch(docText, /\beight shipped (models|voices)\b/i, `${docName} must not contain stale eight-model copy`);
}

checkDocs(md, 'INTEGRATION.md');
checkDocs(html, 'docs/integrate.html');

// 4b. Verify README.md, docs/tiers.json, and docs/compare/manifest.json agree on all 9 canonical models
for (const id of canonicalModelIds) {
  assert.ok(readme.includes(id), `README.md must document canonical model "${id}"`);
}
assert.doesNotMatch(readme, /\bseven shipped (models|voices)\b/i, 'README.md must not contain stale seven-model copy');
assert.doesNotMatch(readme, /\beight shipped (models|voices)\b/i, 'README.md must not contain stale eight-model copy');

const tierModelIds = (tiersDoc.manifest_v1?.models || []).map(m => m.id);
assert.equal(tierModelIds.length, 9, `docs/tiers.json must ship 9 models, found ${tierModelIds.length}`);
for (const id of canonicalModelIds) {
  assert.ok(tierModelIds.includes(id), `docs/tiers.json must include canonical model "${id}"`);
}

const CLIP_KEY_BY_TIER = {
  'sakhiya-2': 'v2b',
  'sakhiya-2-lite': 'micro-am2',
  'sakhiya-2-nano': 'nano',
  'sakhiya-2-femto': 'femto',
};
for (const id of canonicalModelIds) {
  const clipKey = CLIP_KEY_BY_TIER[id] || id;
  assert.ok(compareManifest.clips && compareManifest.clips[clipKey], `docs/compare/manifest.json must include clips for "${id}" (key "${clipKey}")`);
}
const neSents = compareManifest.sentences.filter(s => (s.lang || 'ne') === 'ne');
const enSents = compareManifest.sentences.filter(s => s.lang === 'en');
const biSents = compareManifest.sentences.filter(s => s.lang === 'ne-en');
assert.ok(neSents.length >= 1, 'docs/compare/manifest.json must include Nepali sentences');
assert.ok(enSents.length >= 1, 'docs/compare/manifest.json must include English sentences');
assert.ok(biSents.length >= 2, 'docs/compare/manifest.json must include code-switched Bilingual ("ne-en") sentences');
for (const biModel of ['sakhiya-laya-bi', 'sakhiya-2-lite-bi']) {
  const voiceClips = Object.values(compareManifest.clips[biModel])[0];
  for (const s of [...neSents, ...enSents, ...biSents]) {
    const clip = voiceClips[s.id];
    assert.ok(clip && clip.file, `docs/compare/manifest.json must include clip for ${biModel} / ${s.id}`);
    assert.ok(Array.isArray(comparePeaks[clip.file]) && comparePeaks[clip.file].length === 100,
      `docs/compare/peaks.json must include 100-bin peaks for ${clip.file}`);
  }
}

// Verify docs/integrate.html includes accessible copy-button wiring for code blocks
assert.match(html, /copy-btn/, 'docs/integrate.html must render copy buttons for code blocks');
assert.match(html, /aria-label/, 'docs/integrate.html copy buttons must have aria-label');
assert.match(html, /Copied/, 'docs/integrate.html copy buttons must show copied feedback');

// 5. Verify ESM wrapper (index.mjs) exports, hosted base fallback, and self-hosting overrides
const esm = await import('../index.mjs');
assert.equal(esm.DEFAULT_BASE, 'https://nikithamal.github.io/Sakhiya/');
assert.equal(esm.default, esm.Sakhiya, 'index.mjs default export must equal named Sakhiya export');
assert.equal(esm.Sakhiya.base, 'https://nikithamal.github.io/Sakhiya/', 'ESM wrapper must default base to hosted GitHub Pages runtime');
for (const key of sdkKeys) {
  assert.ok(key in esm.Sakhiya, `index.mjs Sakhiya export is missing "${key}"`);
  assert.ok(key in esm, `index.mjs named exports are missing "${key}"`);
}

// Verify ESM load() defaults base to hosted URL when document.currentScript is unavailable,
// while preserving explicit base and ort overrides for self-hosting.
const initMessages = [];
const prevWindow = globalThis.window;
const prevDocument = globalThis.document;
const prevLocation = globalThis.location;
const prevWorker = globalThis.Worker;
const prevAudioContext = globalThis.AudioContext;

try {
  globalThis.window = globalThis;
  globalThis.document = { currentScript: null };
  globalThis.location = new URL('https://consumer.example/app/');
  globalThis.AudioContext = MockClock;
  globalThis.Worker = class RecordingWorker {
    postMessage(msg) {
      if (msg.type === 'init') {
        initMessages.push(msg);
        queueMicrotask(() => this.onmessage({ data: { id: msg.id, type: 'ready', info: { sampleRate: 24000 } } }));
      }
    }
    terminate() {}
  };

  const defaultVoice = await esm.Sakhiya.load({ model: 'sakhiya-laya' });
  defaultVoice.dispose();
  assert.equal(initMessages[0].base, 'https://nikithamal.github.io/Sakhiya/');
  assert.equal(initMessages[0].fallbackModelUrl, 'https://nikithamal.github.io/Sakhiya/models/sakhiya-laya/');

  const customVoice = await esm.Sakhiya.load({
    model: 'sakhiya-laya',
    base: '/sakhiya/',
    ort: '/sakhiya/ort/'
  });
  customVoice.dispose();
  assert.equal(initMessages[1].base, 'https://consumer.example/sakhiya/');
  assert.equal(initMessages[1].ort, 'https://consumer.example/sakhiya/ort/');
  assert.equal(initMessages[1].fallbackModelUrl, 'https://consumer.example/sakhiya/models/sakhiya-laya/');
} finally {
  if (prevWindow === undefined) delete globalThis.window; else globalThis.window = prevWindow;
  if (prevDocument === undefined) delete globalThis.document; else globalThis.document = prevDocument;
  if (prevLocation === undefined) delete globalThis.location; else globalThis.location = prevLocation;
  if (prevWorker === undefined) delete globalThis.Worker; else globalThis.Worker = prevWorker;
  if (prevAudioContext === undefined) delete globalThis.AudioContext; else globalThis.AudioContext = prevAudioContext;
}

console.log('PASS: ESM package exports, TypeScript declarations, and developer documentation parity checks succeeded.');
