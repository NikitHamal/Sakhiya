// Unit and contract tests for worker control wiring, pause scaling, and Studio capability gating.
import assert from 'node:assert/strict';
import { readdirSync, readFileSync, existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';
import { setImmediate as flush } from 'node:timers/promises';

const source = name => readFileSync(new URL('../docs/' + name, import.meta.url), 'utf8');

// 1. Verify docs/tiers.json supported_controls in both tiers[] and manifest_v1.models[]
{
  const tiersDoc = JSON.parse(source('tiers.json'));
  const expected = {
    'sakhiya-studio-mini': ['speed', 'pause', 'energy'],
    'sakhiya-laya': ['speed', 'pause', 'expression', 'pitch', 'energy'],
    'sakhiya-laya-v2': ['speed', 'pause', 'expression', 'pitch', 'energy'],
    'sakhiya-laya-en': ['speed', 'pause', 'expression', 'pitch', 'energy'],
    'sakhiya-laya-bi': ['speed', 'pause', 'expression', 'pitch', 'energy'],
    'sakhiya-2': ['speed', 'pause', 'expression', 'pitch', 'energy'],
    'sakhiya-2-lite': ['speed', 'pause', 'expression', 'pitch', 'energy'],
    'sakhiya-2-lite-bi': ['speed', 'pause', 'expression', 'pitch', 'energy'],
    'sakhiya-2-nano': ['speed', 'pause', 'expression', 'pitch', 'energy'],
    'sakhiya-2-femto': ['speed', 'pause', 'expression', 'pitch', 'energy'],
  };
  for (const t of tiersDoc.tiers) {
    assert.deepEqual(t.supported_controls, expected[t.id], `tiers[].supported_controls mismatch for ${t.id}`);
  }
  for (const m of tiersDoc.manifest_v1.models) {
    assert.deepEqual(m.supported_controls, expected[m.id], `manifest_v1.models[].supported_controls mismatch for ${m.id}`);
  }
}

// 2. Verify docs/sakhiya-worker.js engineOptions() passes expression and uses default_speed fallback
{
  const capturedOpts = [];
  const configs = {
    'studio-mini': { sample_rate: 24000, default_speed: 1.04, default_spk: 2, model_rev: 'r1' },
    'laya': { sample_rate: 24000, default_speed: 1.0, default_pitch_range: 1.0, default_spk: 0, model_rev: 'r2' },
    'v2b': { sample_rate: 24000, default_spk: 0, model_rev: 'r3' },
  };
  let activeKind = 'studio-mini';
  const posted = [];
  const workerEnv = vm.createContext({
    console, URL, Promise, Map, Set, Float32Array, Uint8Array, performance,
    postMessage(msg) { posted.push(msg); },
    importScripts() {
      workerEnv.SK = {
        load: () => Promise.resolve(),
        expand: t => t,
        normalizeAsync: async t => t,
      };
      workerEnv.STYLES = { neutral: { pause_scale: 1, pitch_scale: 1, pitch_shift: 0, energy_scale: 1 } };
      workerEnv.MC = { registerModel() {} };
      workerEnv.SakhiyaWeb = class {
        constructor() { this.sess = {}; this.cfg = null; this.loadMs = 1; }
        async init() {
          if (activeKind === 'v2b') this.sess.single = { inputNames: ['dur_mult'] };
          else this.sess = {};
        }
        clearSpeech(wav) { return wav; }
        async say(text, opts) {
          capturedOpts.push({ kind: activeKind, opts });
          return { wav: Float32Array.of(0.1, 0.2), sr: 24000, norm: text, phones: 'p' };
        }
      };
    },
    fetch(url) {
      if (url.includes('laya')) activeKind = 'laya';
      else if (url.includes('v2b')) activeKind = 'v2b';
      else activeKind = 'studio-mini';
      return Promise.resolve({ ok: true, async json() { return configs[activeKind]; } });
    },
  });
  workerEnv.self = workerEnv;
  vm.runInContext(source('sakhiya-worker.js'), workerEnv, { filename: 'sakhiya-worker.js' });

  workerEnv.onmessage({ data: { type: 'init', id: 1, base: 'https://example.org/', ort: 'https://ort.test/', v: '108', modelUrl: 'https://example.org/models/sakhiya-studio-mini/' } });
  workerEnv.onmessage({ data: { type: 'speak', id: 2, text: 'नमस्ते।', opts: { speed: 1.0, pause: 2.5 }, group: 1 } });
  workerEnv.onmessage({ data: { type: 'switchModel', id: 3, modelUrl: 'https://example.org/models/sakhiya-laya/' } });
  workerEnv.onmessage({ data: { type: 'speak', id: 4, text: 'नमस्ते।', opts: { speed: 1.0, expression: 1.8, pause: 2.0 }, group: 2 } });
  workerEnv.onmessage({ data: { type: 'speak', id: 5, text: 'नमस्ते।', opts: {}, group: 3 } });
  workerEnv.onmessage({ data: { type: 'switchModel', id: 6, modelUrl: 'https://example.org/models/v2b/' } });
  workerEnv.onmessage({ data: { type: 'speak', id: 7, text: 'नमस्ते।', opts: { speed: 1.0 }, group: 4 } });
  for (let i = 0; i < 10; i++) await flush();

  assert.equal(capturedOpts.length, 4);
  assert.ok(Math.abs(capturedOpts[0].opts.rate - 1.04) < 1e-6, 'Studio Mini at 1.00x must use default_speed 1.04');
  assert.equal(capturedOpts[0].opts.pause_scale, 2.5);
  assert.equal(capturedOpts[1].opts.rate, 1.0);
  assert.equal(capturedOpts[1].opts.expression, 1.8, 'Laya must receive expression option');
  assert.equal(capturedOpts[1].opts.pitch_scale, 1.8);
  assert.equal(capturedOpts[1].opts.pause_scale, 2.0);
  assert.equal(capturedOpts[2].opts.expression, 1.0, 'Omitted expression must default to default_pitch_range/1.0');
  assert.equal(capturedOpts[2].opts.pause_scale, 1.0, 'Omitted pause must default to 1.0');
  assert.ok(Math.abs(capturedOpts[3].opts.rate - 1.0) < 1e-6, 'Sakhiya 2 ctl model without default_speed must default to 1.0');
}

// 2b. Regression test: every shipped docs/models/*/config.json resolves to rate 1.0 unless explicitly configured
{
  const modelsRoot = fileURLToPath(new URL('../docs/models', import.meta.url));
  const modelDirs = readdirSync(modelsRoot, { withFileTypes: true })
    .filter(d => d.isDirectory() && existsSync(path.join(modelsRoot, d.name, 'config.json')))
    .map(d => d.name)
    .sort();
  assert.ok(modelDirs.length >= 10, `Expected at least 10 shipped model configs, found ${modelDirs.length}`);

  const loadedConfigs = Object.fromEntries(
    modelDirs.map(name => [name, JSON.parse(readFileSync(path.join(modelsRoot, name, 'config.json'), 'utf8'))])
  );
  const captured = [];
  let activeModel = modelDirs[0];
  const workerEnv = vm.createContext({
    console, URL, Promise, Map, Set, Float32Array, Uint8Array, performance,
    postMessage() {},
    importScripts() {
      workerEnv.SK = {
        load: () => Promise.resolve(),
        expand: t => t,
        normalizeAsync: async t => t,
      };
      workerEnv.STYLES = { neutral: { pause_scale: 1, pitch_scale: 1, pitch_shift: 0, energy_scale: 1 } };
      workerEnv.MC = { registerModel() {} };
      workerEnv.SakhiyaWeb = class {
        constructor() { this.sess = {}; this.cfg = null; this.loadMs = 1; }
        async init() {
          const cfg = loadedConfigs[activeModel];
          if (Array.isArray(cfg.controls) && cfg.controls.includes('dur_mult')) {
            this.sess = { single: { inputNames: cfg.controls } };
          } else {
            this.sess = {};
          }
        }
        clearSpeech(wav) { return wav; }
        async say(text, opts) {
          captured.push({ model: activeModel, rate: opts.rate });
          return { wav: Float32Array.of(0.1, 0.2), sr: 24000, norm: text, phones: 'p' };
        }
      };
    },
    fetch(url) {
      const m = /\/models\/([^/]+)\/config\.json/.exec(url);
      assert.ok(m && loadedConfigs[m[1]], `Unexpected config URL: ${url}`);
      activeModel = m[1];
      return Promise.resolve({ ok: true, async json() { return loadedConfigs[activeModel]; } });
    },
  });
  workerEnv.self = workerEnv;
  vm.runInContext(source('sakhiya-worker.js'), workerEnv, { filename: 'sakhiya-worker.js' });

  let id = 1;
  for (let i = 0; i < modelDirs.length; i++) {
    const name = modelDirs[i];
    const modelUrl = `https://example.org/models/${name}/`;
    if (i === 0) {
      workerEnv.onmessage({ data: { type: 'init', id: id++, base: 'https://example.org/', ort: 'https://ort.test/', v: '108', modelUrl } });
    } else {
      workerEnv.onmessage({ data: { type: 'switchModel', id: id++, modelUrl } });
    }
    workerEnv.onmessage({ data: { type: 'speak', id: id++, text: 'नमस्ते।', opts: { speed: 1.0 }, group: i + 1 } });
  }
  for (let i = 0; i < modelDirs.length * 4 + 10; i++) await flush();

  assert.equal(captured.length, modelDirs.length, 'Expected one captured speak call per shipped model');
  for (const { model, rate } of captured) {
    const cfg = loadedConfigs[model];
    const expectedRate = cfg.base_rate ?? cfg.default_speed ?? 1.0;
    assert.ok(
      Math.abs(rate - expectedRate) < 1e-6,
      `Shipped model ${model} resolved default rate ${rate}, expected ${expectedRate}`
    );
    if (cfg.base_rate == null && cfg.default_speed == null) {
      assert.equal(rate, 1.0, `Model ${model} without explicit rate must default to 1.0`);
    }
  }
  assert.equal(loadedConfigs['sakhiya-2'].default_speed, 1.0, 'sakhiya-2/config.json must explicitly set default_speed: 1.0');
  assert.equal(loadedConfigs['v2b'].default_speed, 1.0, 'v2b/config.json must explicitly set default_speed: 1.0');
}

// 3. Verify _sayStudio() and _sayLaya() scale silence gaps and commaMin by clamped pause_scale
{
  const ttsEnv = vm.createContext({
    console, performance, Float32Array, Int32Array, BigInt64Array, Uint8Array, BigInt, Math, Map, Set,
    ort: {
      Tensor: class {
        constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; }
      }
    },
    SK: {
      normalizeAsync: async t => t,
      vocaSymbols: chunk => {
        const sym = chunk.includes(',') ? ['<s>', 'k', ',', 'a', '</s>'] : ['<s>', 'k', 'a', '</s>'];
        return { sym, stress: sym.map(() => 0) };
      }
    },
    LayaSF: {
      synthesize(_h, _n, _f0, T) { return new Float32Array(T * 256).fill(0.2); }
    },
  });
  ttsEnv.window = ttsEnv;
  ttsEnv.self = ttsEnv;
  vm.runInContext(source('prosody.js'), ttsEnv, { filename: 'prosody.js' });
  vm.runInContext(source('tts.js'), ttsEnv, { filename: 'tts.js' });

  // _sayStudio gap scaling + clamping
  const studio = new ttsEnv.SakhiyaWeb();
  studio.studio = true;
  studio.cfg = {
    sample_rate: 24000, default_steps: 1, default_temp: 0.0, default_speed: 1.04,
    symbols: ['_', '|', '<s>', '</s>', ',', 'k', 'a'],
    mel_mean: new Array(100).fill(0), mel_std: new Array(100).fill(1),
  };
  studio._istftCenter = () => new Float32Array(1200).fill(0.5);
  studio._trimEdges = w => w;
  studio.sess = {
    s_bb: { run: async () => ({ aco: { dims: [1, 4, 1] } }) },
    s_cfm: { run: async () => ({ velocity: { data: new Float32Array(400) } }) },
    s_voc: { run: async () => ({ real: { data: new Float32Array(1) }, imag: { data: new Float32Array(1) } }) },
  };
  const studioPlan = studio._splitToPlan('पहिलो। दोस्रो।', false);
  assert.equal(studioPlan.length, 2, '_splitToPlan must split two Nepali sentences');
  assert.ok(studioPlan[0].gapMs > 0, 'Expected positive inter-sentence gapMs from _splitToPlan');
  const baseStudioGap = studioPlan[0].gapMs;
  const s1 = await studio._sayStudio('पहिलो। दोस्रो।', { pause_scale: 1.0 });
  const s25 = await studio._sayStudio('पहिलो। दोस्रो।', { pause_scale: 2.5 });
  const sClampedHigh = await studio._sayStudio('पहिलो। दोस्रो।', { pause_scale: 10.0 });
  const sClampedLow = await studio._sayStudio('पहिलो। दोस्रो।', { pause_scale: 0.05 });
  const sDefault = await studio._sayStudio('पहिलो। दोस्रो।', {});
  assert.equal(sDefault.wav.length, s1.wav.length, '_sayStudio default pause_scale must equal 1.0');
  assert.equal(s25.wav.length - s1.wav.length, Math.round(baseStudioGap * 2.5 * 24) - Math.round(baseStudioGap * 1.0 * 24));
  assert.equal(sClampedHigh.wav.length, s25.wav.length, '_sayStudio pause_scale must clamp at 2.5');
  assert.equal(sClampedLow.wav.length, 2400 + Math.round(baseStudioGap * 0.3 * 24), '_sayStudio pause_scale must clamp at 0.3');

  // _sayLaya gap scaling + commaMin scaling + clamping
  const laya = new ttsEnv.SakhiyaWeb();
  laya.laya = true;
  laya.cfg = {
    sample_rate: 24000, default_speed: 1.0, default_pitch_range: 1.0,
    comma_id: 4, comma_min_frames: 12,
    symbols: ['_', '|', '<s>', '</s>', ',', 'k', 'a'],
    phone_ids: [5, 6], edge_ids: [2, 3], vowel_ids: [6],
  };
  let lastPitchRange = null;
  laya.sess = {
    c_enc: {
      run: async ({ tokens }) => {
        const L = tokens.dims[1];
        return {
          hidden: { data: new Float32Array(L * 4), dims: [1, L, 4] },
          dur_log: { data: new Float32Array(L).fill(Math.log1p(2)) },
          pause_logit: { data: new Float32Array(L).fill(1) },
        };
      }
    },
    c_dec: {
      run: async ({ pitch_range }) => {
        lastPitchRange = pitch_range.data[0];
        return { h_coeffs: { data: new Float32Array(1) }, n_coeffs: { data: new Float32Array(1) }, f0_hz: { data: new Float32Array(1) } };
      }
    }
  };
  const layaPlan = laya._splitToPlan('क, ख। ग।', false);
  assert.equal(layaPlan.length, 2, '_splitToPlan must split two Nepali sentences for Laya');
  assert.ok(layaPlan[0].gapMs > 0, 'Expected positive inter-sentence gapMs for Laya');
  const baseLayaGap = layaPlan[0].gapMs;
  const c1 = await laya._sayLaya('क, ख। ग।', { pause_scale: 1.0, expression: 1.5 });
  assert.equal(lastPitchRange, 1.5);
  const c25 = await laya._sayLaya('क, ख। ग।', { pause_scale: 2.5, expression: 1.5 });
  const cClampedHigh = await laya._sayLaya('क, ख। ग।', { pause_scale: 10.0, expression: 1.5 });
  const cDefault = await laya._sayLaya('क, ख। ग।', {});
  assert.equal(cDefault.wav.length, c1.wav.length, '_sayLaya default pause_scale must equal 1.0');
  assert.equal(cClampedHigh.wav.length, c25.wav.length, '_sayLaya pause_scale must clamp at 2.5');
  // Inline comma stays in one chunk and scales commaMin (max(14, comma_min_frames) * pause_scale frames * 256 samples),
  // plus the scaled inter-sentence gap (no 75ms digital-zero comma split)
  const commaMin1 = Math.max(1, Math.round(Math.max(14, laya.cfg.comma_min_frames) * 1.0));
  const commaMin25 = Math.max(1, Math.round(Math.max(14, laya.cfg.comma_min_frames) * 2.5));
  assert.equal(
    c25.wav.length - c1.wav.length,
    (commaMin25 - commaMin1) * 256 +
      (Math.round(baseLayaGap * 2.5 * 24) - Math.round(baseLayaGap * 1.0 * 24))
  );

  // _sayLaya pitch_shift + STYLES preset resolution on ONNX+JS and GGUF+WASM
  const capturedF0 = [];
  ttsEnv.LayaSF.synthesize = (_h, _n, f0, T) => {
    capturedF0.push(Array.from(f0.subarray(0, T)));
    return new Float32Array(T * 256).fill(0.2);
  };
  laya.cfg.f0_min = 50.0;
  laya.cfg.f0_max = 1100.0;
  laya.sess.c_dec.run = async ({ expanded_hidden, pitch_range }) => {
    lastPitchRange = pitch_range.data[0];
    const T = expanded_hidden.dims[1];
    return {
      h_coeffs: { data: new Float32Array(T) },
      n_coeffs: { data: new Float32Array(T) },
      f0_hz: { data: new Float32Array(T).fill(200.0) },
    };
  };
  await laya._sayLaya('क।', {});
  await laya._sayLaya('क।', { pitch_shift: 0.2 });
  await laya._sayLaya('क।', { style: 'expressive' });
  await laya._sayLaya('क।', { style: 'expressive', pitch_shift: 0.1 });
  assert.ok(Math.abs(capturedF0[0][0] - 200.0) < 1e-4, 'neutral pitch_shift=0 must leave f0 untouched');
  assert.ok(Math.abs(capturedF0[1][0] - 200.0 * Math.exp(0.2)) < 1e-2, 'pitch_shift=0.2 must scale f0 by exp(0.2)');
  assert.ok(Math.abs(capturedF0[2][0] - 200.0 * Math.exp(0.08)) < 1e-2, 'expressive style must apply +0.08 pitch offset');
  assert.ok(Math.abs(capturedF0[3][0] - 200.0 * Math.exp(0.18)) < 1e-2, 'style + caller pitch_shift must combine');

  const ggufShifts = [];
  laya.sess.laya_gguf = {
    synthesizeChunk(o) {
      ggufShifts.push(o.pitchShift);
      return { wav: new Float32Array(256).fill(0.1), durations: Int32Array.of(1), hiss: Uint8Array.of(0) };
    }
  };
  await laya._sayLaya('क।', {});
  await laya._sayLaya('क।', { pitch_shift: 0.2 });
  await laya._sayLaya('क।', { style: 'news' });
  assert.deepEqual(ggufShifts.map(v => Number(v.toFixed(4))), [0, 0.2, -0.03], 'GGUF synthesizeChunk must receive resolved pitchShift');
}

console.log('PASS: worker options, pause scaling, and manifest supported_controls tests succeeded.');
